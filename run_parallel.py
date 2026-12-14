#!/usr/bin/env python
"""병렬 추론 실행 및 측정: Δ 데이터 분할 + 공유 메모리 + 동적 스케줄링.

    python run_parallel.py data/lubm500 --procs 8 [--chunks-per-proc 8] [--rep 1] [--verify]

reasoner.semi_naive의 루프를 그대로 쓰고, 3단계(규칙 적용)만 병렬로 바꿔 끼운다.

매 회차 (master)
    1. 공유:   F(키 + Join 인덱스)와 Δ를 공유 메모리에 복사        → t_share
    2. 분배:   Δ를 p × chunks_per_proc 조각으로 나눠 작업 제출       → 일꾼은 번호 범위만 받음
    3. 계산:   일꾼이 공유 메모리를 읽어 apply_rules 수행, 후보 반환   → t_compute (일꾼이 잰 시간)
    4. 수집:   모든 결과를 기다림 (barrier)                           → t_eval = 1~4 전체
    이후 중복 제거·갱신은 semi_naive가 순차로 수행                    → t_dedup, t_update

일꾼은 공유 메모리를 읽기만 하고, 쓰기는 master만 한다 (락 불필요).
"""
import os
import time
import argparse
import multiprocessing as mp
from multiprocessing import shared_memory
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from reasoner import load_dataset, Schema, Codec, FactStore, apply_rules, semi_naive
from run_serial import save_run, summarize


# ---------------------------------------------------------------- 공유 메모리

def to_shared(arrays):
    """{이름: 배열} → 공유 메모리에 복사. (세그먼트 목록, 일꾼에게 보낼 설명서)"""
    segs, spec = [], {}
    for name, a in arrays.items():
        shm = shared_memory.SharedMemory(create=True, size=max(a.nbytes, 1))
        np.ndarray(a.shape, dtype=a.dtype, buffer=shm.buf)[...] = a
        segs.append(shm)
        spec[name] = (shm.name, a.shape, a.dtype.str)
    return segs, spec


def release(segs):
    for shm in segs:
        shm.close()
        shm.unlink()


# ---------------------------------------------------------------- 일꾼

_W = {}   # 일꾼 프로세스 전역: 스키마, 코덱, 현재 회차의 공유 메모리


def _attach(name):
    try:                                    # Python 3.13+: 일꾼은 추적하지 않음 (master가 해제)
        return shared_memory.SharedMemory(name=name, track=False)
    except TypeError:                       # Python 3.12 이하
        return shared_memory.SharedMemory(name=name)


def _worker_init(schema, codec, barrier):
    _W["S"], _W["codec"], _W["barrier"] = schema, codec, barrier
    _W["round"], _W["segs"] = None, []


def _worker_task(round_id, spec, lo, hi):
    """Δ[lo:hi]에 규칙을 적용한다. 회차가 바뀌면 그 회차의 공유 메모리에 새로 붙는다."""
    if _W["round"] != round_id:
        for shm in _W["segs"]:
            shm.close()
        _W["segs"], arrs = [], {}
        for name, (shm_name, shape, dtype) in spec.items():
            shm = _attach(shm_name)
            _W["segs"].append(shm)
            arrs[name] = np.ndarray(shape, dtype=np.dtype(dtype), buffer=shm.buf)
        S = _W["S"]
        _W["delta"] = arrs.pop("delta")
        _W["F"] = FactStore.from_arrays(_W["codec"], S.join_preds, arrs)
        _W["round"] = round_id
    t = time.perf_counter()
    cand = apply_rules(_W["delta"][lo:hi], _W["F"], _W["S"])
    return cand, time.perf_counter() - t


# ---------------------------------------------------------------- master

class ParallelEvaluator:
    """semi_naive에 끼워 넣는 병렬 규칙 적용. 회차별 세부 시간을 log에 남긴다."""

    def __init__(self, pool, procs, chunks_per_proc):
        self.pool, self.procs, self.cpp = pool, procs, chunks_per_proc
        self.round, self.log = 0, []

    def __call__(self, delta, F, S):
        self.round += 1
        t0 = time.perf_counter()
        segs, spec = to_shared({**F.arrays(), "delta": np.ascontiguousarray(delta)})
        t1 = time.perf_counter()

        n_chunks = min(len(delta), self.procs * self.cpp)
        bounds = np.linspace(0, len(delta), n_chunks + 1, dtype=np.int64)
        futures = [self.pool.submit(_worker_task, self.round, spec, int(lo), int(hi))
                   for lo, hi in zip(bounds[:-1], bounds[1:]) if hi > lo]
        results = [f.result() for f in futures]            # barrier
        t2 = time.perf_counter()
        release(segs)

        compute = [c for _, c in results]
        self.log.append({"t_share": t1 - t0, "t_compute_sum": sum(compute),
                         "t_compute_max": max(compute) if compute else 0.0,
                         "chunks": len(futures)})
        return np.concatenate([c for c, _ in results]) if results else np.empty(0, np.int64)


def _startup(_):
    """모든 일꾼이 하나씩 받을 때까지 barrier에서 기다린다 → p개가 모두 떠 있음을 보장."""
    _W["barrier"].wait(timeout=120)
    return os.getpid()


def run_parallel(data_dir, procs, chunks_per_proc=8):
    abox, tbox, vocab, n_terms = load_dataset(data_dir)
    ctx = mp.get_context("spawn")             # macOS·Linux에서 같은 방식으로 프로세스 시작

    t0 = time.perf_counter()
    S = Schema(tbox, vocab)                                   # 1단계
    codec = Codec.for_dataset(abox, tbox, n_terms)
    t1 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=procs, mp_context=ctx,
                             initializer=_worker_init, initargs=(S, codec, ctx.Barrier(procs))) as pool:
        pids = set(pool.map(_startup, range(procs)))         # 일꾼을 미리 모두 띄움
        assert len(pids) == procs, f"일꾼 {len(pids)}/{procs}개만 시작됨"
        t2 = time.perf_counter()
        ev = ParallelEvaluator(pool, procs, chunks_per_proc)
        F, stats = semi_naive(abox, S, codec, evaluate=ev)    # 2~6단계
        t3 = time.perf_counter()

    iters = [{**st, **lg} for st, lg in zip(stats[1:], ev.log)]
    run = {"mode": "parallel", "dataset": os.path.basename(os.path.normpath(data_dir)),
           "procs": procs, "chunks_per_proc": chunks_per_proc,
           "total": t3 - t0, "schema": t1 - t0, "pool_start": t2 - t1,
           "share": sum(i["t_share"] for i in iters),
           "compute_sum": sum(i["t_compute_sum"] for i in iters),
           "compute_max": sum(i["t_compute_max"] for i in iters),
           "facts_in": len(abox), "closure": len(F.keys), **summarize(stats)}
    return F, run, iters


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir")
    ap.add_argument("--procs", type=int, required=True, help="일꾼 프로세스 수 p")
    ap.add_argument("--chunks-per-proc", type=int, default=8, help="일꾼당 조각 수 (동적 스케줄링)")
    ap.add_argument("--rep", type=int, default=0, help="반복 번호 (0 = warm-up)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--verify", action="store_true", help="순차 결과와 폐포 비교 (측정 제외)")
    args = ap.parse_args()

    F, run, iters = run_parallel(args.data_dir, args.procs, args.chunks_per_proc)
    run["rep"] = args.rep
    save_run(args.out, run, iters)
    print(f"[parallel p={args.procs}] {run['dataset']} rep={args.rep}  total {run['total']:.2f}s  "
          f"(pool {run['pool_start']:.2f} eval {run['eval']:.2f} [share {run['share']:.2f} "
          f"compute sum {run['compute_sum']:.2f}] dedup {run['dedup']:.2f} update {run['update']:.2f} "
          f"init {run['init']:.2f})  closure {run['closure']:,}")

    if args.verify:
        from run_serial import run_serial
        F_ser, _, _ = run_serial(args.data_dir)
        same = np.array_equal(F.keys, F_ser.keys)
        print(f"[verify] 순차 폐포 {len(F_ser.keys):,} / 병렬 폐포 {len(F.keys):,} → "
              f"{'일치' if same else '불일치'}")
        raise SystemExit(0 if same else 1)
