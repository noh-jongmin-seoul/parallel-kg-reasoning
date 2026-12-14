#!/usr/bin/env python
"""순차 추론 실행 및 측정 (T_serial).

    python run_serial.py data/lubm500 [--rep 1] [--out results]

결과 (out 폴더에 한 줄씩 추가)
    runs.csv   실행 1회 = 1줄 (전체·단계별 시간, 폐포 크기, 환경)
    iters.csv  회차 1개 = 1줄 (회차별 Δ 크기와 단계별 시간)
"""
import os
import sys
import csv
import time
import socket
import argparse
import platform
from datetime import datetime

import numpy as np

from reasoner import load_dataset, Schema, Codec, semi_naive


RUN_FIELDS = ["timestamp", "host", "mode", "dataset", "procs", "chunks_per_proc", "rep",
              "total", "schema", "init", "pool_start", "eval", "share", "compute_sum",
              "compute_max", "dedup", "update", "iters", "facts_in", "closure",
              "cpu_count", "python", "numpy"]
ITER_FIELDS = ["timestamp", "mode", "dataset", "procs", "rep", "iter", "delta", "candidates",
               "new", "facts", "t_eval", "t_share", "t_compute_sum", "t_compute_max",
               "t_dedup", "t_update"]


def append_csv(path, fields, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def save_run(out_dir, run, iters):
    """측정 결과를 runs.csv, iters.csv에 추가한다. run_parallel.py도 함께 쓴다."""
    os.makedirs(out_dir, exist_ok=True)
    env = {"timestamp": datetime.now().isoformat(timespec="seconds"),
           "host": socket.gethostname(), "cpu_count": os.cpu_count(),
           "python": platform.python_version(), "numpy": np.__version__}
    run = {**env, **run}
    append_csv(os.path.join(out_dir, "runs.csv"), RUN_FIELDS, [run])
    keys = ("timestamp", "mode", "dataset", "procs", "rep")
    append_csv(os.path.join(out_dir, "iters.csv"), ITER_FIELDS,
               [{**{k: run[k] for k in keys}, **it} for it in iters])


def summarize(stats):
    """semi_naive 회차 기록을 합산한다."""
    its = stats[1:]
    return {"init": stats[0]["seconds"],
            "eval": sum(r["t_eval"] for r in its),
            "dedup": sum(r["t_dedup"] for r in its),
            "update": sum(r["t_update"] for r in its),
            "iters": len(its)}


def run_serial(data_dir):
    abox, tbox, vocab, n_terms = load_dataset(data_dir)
    t0 = time.perf_counter()
    S = Schema(tbox, vocab)                                   # 1단계
    codec = Codec.for_dataset(abox, tbox, n_terms)
    t1 = time.perf_counter()
    F, stats = semi_naive(abox, S, codec)                     # 2~6단계
    t2 = time.perf_counter()
    run = {"mode": "serial", "dataset": os.path.basename(os.path.normpath(data_dir)),
           "procs": 1, "total": t2 - t0, "schema": t1 - t0, "pool_start": 0.0,
           "facts_in": len(abox), "closure": len(F.keys), **summarize(stats)}
    return F, run, stats[1:]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir")
    ap.add_argument("--rep", type=int, default=0, help="반복 번호 (0 = warm-up)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    F, run, iters = run_serial(args.data_dir)
    run["rep"] = args.rep
    save_run(args.out, run, iters)
    print(f"[serial] {run['dataset']} rep={args.rep}  total {run['total']:.2f}s  "
          f"(eval {run['eval']:.2f} dedup {run['dedup']:.2f} update {run['update']:.2f} "
          f"init {run['init']:.2f})  closure {run['closure']:,}")
    sys.exit(0)
