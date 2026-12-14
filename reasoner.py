#!/usr/bin/env python
"""추론 핵심 로직 (순차·병렬 공용).

구성
    load_dataset      abox.npy, tbox.npy, vocab.json 읽기
    Schema            1단계 스키마 컴파일: 온톨로지 → 규칙용 조회 표
    FactStore         사실 창고 F: 정렬된 키 배열 + Join용 술어별 인덱스
    apply_rules       3단계 규칙 적용: Δ 조각 → 후보 사실 (병렬 대상)
    semi_naive        Semi-naive 반복 루프 (규칙 적용 방식만 바꿔 끼움)

규칙 (OWL 2 RL 중 Univ-Bench 해당분 10개)
    cax-sco, prp-spo1, prp-dom, prp-rng, prp-inv1/2, prp-trp,
    cls-svf1, cls-int1, cls-int2

표현
    사실 (s, p, o)는 정수 ID 세 개. 집합 연산을 위해 int64 키 하나로 합친다.
    key = s << (b+pb) | p << b | o   (b = 용어 ID 비트 수, pb = 술어 ID 비트 수)
"""
import os
import json
import time

import numpy as np


# ---------------------------------------------------------------- 데이터

def load_dataset(data_dir):
    abox = np.load(os.path.join(data_dir, "abox.npy")).astype(np.int64)
    tbox = np.load(os.path.join(data_dir, "tbox.npy")).astype(np.int64)
    with open(os.path.join(data_dir, "vocab.json"), encoding="utf-8") as f:
        vocab = json.load(f)
    with open(os.path.join(data_dir, "meta.json"), encoding="utf-8") as f:
        n_terms = json.load(f)["terms"]
    return abox, tbox, vocab, n_terms


class Codec:
    """(s, p, o) ↔ int64 키.

    주어·목적어는 모든 용어 ID가 들어가야 하지만, 술어는 온톨로지 속성뿐이라 ID가 작다
    (prepare_data.py가 온톨로지를 먼저 인코딩). 그래서 술어 칸은 더 적은 비트를 쓴다.
    LUBM(500)은 용어 1,643만 개(24비트)라 세 칸을 같은 폭으로 하면 72비트가 되어 넘친다.
    """

    def __init__(self, n_terms, max_pred=None):
        self.b = max(1, int(n_terms - 1).bit_length())              # 주어·목적어
        self.pb = max(1, int(n_terms - 1 if max_pred is None else max_pred).bit_length())  # 술어
        if 2 * self.b + self.pb > 63:
            raise ValueError(f"용어 수 {n_terms}가 너무 많아 int64 키에 담을 수 없다")
        self.mask = (1 << self.b) - 1
        self.pmask = (1 << self.pb) - 1

    @classmethod
    def for_dataset(cls, abox, tbox, n_terms):
        """술어 ID의 최댓값으로 술어 칸 폭을 정한다. 추론이 만드는 술어도 온톨로지 속성이다."""
        return cls(n_terms, int(max(tbox.max(), abox[:, 1].max())))

    def encode(self, s, p, o):
        return (s << (self.b + self.pb)) | (p << self.b) | o

    def decode(self, keys):
        return np.stack([keys >> (self.b + self.pb),
                         (keys >> self.b) & self.pmask,
                         keys & self.mask], axis=1)


# ---------------------------------------------------------------- 조회 도구

def make_table(src, dst):
    """(src → dst) 쌍을 src 기준으로 정렬한 조회 표."""
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    order = np.argsort(src, kind="stable")
    return src[order], dst[order]


def sorted_unique(x):
    """정렬 + 인접 비교로 중복 제거.

    numpy 2.x의 np.unique는 해시 방식을 써서 이 데이터의 int64 키에서 수십 배 느렸다
    (LUBM(1) 후보 4.8만 개에 0.37초). 정렬 방식이 훨씬 빠르다.
    """
    x = np.sort(x)
    if len(x) == 0:
        return x
    keep = np.empty(len(x), dtype=bool)
    keep[0] = True
    np.not_equal(x[1:], x[:-1], out=keep[1:])
    return x[keep]


def lookup(a, table):
    """a의 각 값에 대해 표에서 같은 src를 모두 찾는다 (일대다 Join).

    반환: ia (a의 위치), val (찾은 dst). a[ia]와 val이 짝이다.
    """
    keys, vals = table
    lo = np.searchsorted(keys, a, "left")
    hi = np.searchsorted(keys, a, "right")
    cnt = hi - lo
    ia = np.repeat(np.arange(len(a)), cnt)
    offs = np.arange(len(ia)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    return ia, vals[np.repeat(lo, cnt) + offs]


def closure(pairs):
    """{a: {b, ...}} 직접 관계 → 전이 폐포 (자기 자신 제외)."""
    result = {}
    for start in pairs:
        seen, stack = set(), list(pairs[start])
        while stack:
            x = stack.pop()
            if x not in seen:
                seen.add(x)
                stack.extend(pairs.get(x, ()))
        seen.discard(start)
        result[start] = seen
    return result


def table_from_dict(d):
    src = [a for a, bs in d.items() for _ in bs]
    dst = [b for bs in d.values() for b in bs]
    return make_table(src, dst)


# ---------------------------------------------------------------- 1단계: 스키마 컴파일

class Schema:
    """온톨로지(tbox)를 규칙별 조회 표로 정리한다. 순차로 1회 수행."""

    def __init__(self, tbox, vocab):
        v = vocab
        self.TYPE = v["type"]
        s, p, o = (tbox[:, i].tolist() for i in range(3))

        def pairs(pred):
            return [(a, b) for a, q, b in zip(s, p, o) if q == pred]

        def to_dict(prs):
            d = {}
            for a, b in prs:
                d.setdefault(a, set()).add(b)
            return d

        # cax-sco: 클래스 → 상위 클래스 전체 (TBox 폐포)
        self.sco = table_from_dict(closure(to_dict(pairs(v["subClassOf"]))))
        # prp-spo1: 속성 → 상위 속성 전체 (TBox 폐포)
        self.spo = table_from_dict(closure(to_dict(pairs(v["subPropertyOf"]))))
        # prp-dom, prp-rng: 속성 → 클래스
        self.dom = make_table(*zip(*pairs(v["domain"]))) if pairs(v["domain"]) else make_table([], [])
        self.rng = make_table(*zip(*pairs(v["range"]))) if pairs(v["range"]) else make_table([], [])
        # prp-inv1/2: 양방향
        inv = pairs(v["inverseOf"])
        inv = sorted(set(inv) | {(b, a) for a, b in inv})
        self.inv = make_table(*zip(*inv)) if inv else make_table([], [])
        # prp-trp: 전이 속성 목록
        self.trans = [a for a, b in pairs(self.TYPE) if b == v["TransitiveProperty"]]

        # cls-svf1: 제약 R = ∃P.D → (P, D, R)
        on_prop = dict(pairs(v["onProperty"]))
        some = dict(pairs(v["someValuesFrom"]))
        self.svf = [(on_prop[r], some[r], r) for r in on_prop if r in some]

        # cls-int1/2: 클래스 C = C1 ⊓ ... ⊓ Cn (RDF 리스트를 따라가서 멤버 수집)
        first = dict(pairs(v["first"]))
        rest = dict(pairs(v["rest"]))
        self.inter = {}
        for c, head in pairs(v["intersectionOf"]):
            members, node = [], head
            while node != v["nil"]:
                members.append(first[node])
                node = rest[node]
            self.inter[c] = members
        c_m = [(c, m) for c, ms in self.inter.items() for m in ms]
        self.int2 = make_table([c for c, _ in c_m], [m for _, m in c_m])    # C → 멤버
        self.int1 = make_table([m for _, m in c_m], [c for c, _ in c_m])    # 멤버 → C

        # Join 규칙이 F에서 짝을 찾는 술어 (FactStore가 인덱스를 만든다)
        self.join_preds = sorted(set(self.trans) | {p for p, _, _ in self.svf})

    def summary(self):
        return {
            "subClassOf_closure_pairs": len(self.sco[0]),
            "subPropertyOf_closure_pairs": len(self.spo[0]),
            "domain": len(self.dom[0]),
            "range": len(self.rng[0]),
            "inverse_pairs": len(self.inv[0]),
            "transitive": len(self.trans),
            "someValuesFrom": len(self.svf),
            "intersections": len(self.inter),
        }


# ---------------------------------------------------------------- 사실 창고 F

class FactStore:
    """사실 전체 F.

    keys    정렬된 int64 키 (포함 여부 검사, 중복 제거용)
    index   Join 술어별 (주어→목적어 표, 목적어→주어 표)
    모든 내용이 numpy 배열이라 공유 메모리에 그대로 올릴 수 있다 (arrays / from_arrays).
    """

    def __init__(self, codec, keys, join_preds):
        self.codec = codec
        self.keys = keys
        self.join_preds = list(join_preds)
        self.index = {}
        self._build_index(self.keys)

    def _build_index(self, keys):
        spo = self.codec.decode(keys)
        for p in self.join_preds:
            m = spo[:, 1] == p
            s, o = spo[m, 0], spo[m, 2]
            self.index[p] = (make_table(s, o), make_table(o, s))

    def contains(self, q):
        pos = np.searchsorted(self.keys, q)
        pos[pos == len(self.keys)] = 0
        return self.keys[pos] == q

    def update(self, new_keys):
        """5단계: 정렬된 새 키를 F에 끼워 넣고 Join 인덱스를 갱신한다."""
        self.keys = np.insert(self.keys, np.searchsorted(self.keys, new_keys), new_keys)
        spo = self.codec.decode(new_keys)
        for p in self.join_preds:
            m = spo[:, 1] == p
            if not m.any():
                continue
            (ss, so), (os_, oo) = self.index[p]
            s_new, o_new = spo[m, 0], spo[m, 2]
            self.index[p] = (make_table(np.concatenate([ss, s_new]), np.concatenate([so, o_new])),
                             make_table(np.concatenate([os_, o_new]), np.concatenate([oo, s_new])))

    def arrays(self):
        out = {"keys": self.keys}
        for p, ((a, b), (c, d)) in self.index.items():
            out[f"{p}_s_key"], out[f"{p}_s_val"] = a, b
            out[f"{p}_o_key"], out[f"{p}_o_val"] = c, d
        return out

    @classmethod
    def from_arrays(cls, codec, join_preds, arrs):
        self = cls.__new__(cls)
        self.codec, self.join_preds, self.keys = codec, list(join_preds), arrs["keys"]
        self.index = {p: ((arrs[f"{p}_s_key"], arrs[f"{p}_s_val"]),
                          (arrs[f"{p}_o_key"], arrs[f"{p}_o_val"])) for p in join_preds}
        return self


# ---------------------------------------------------------------- 3단계: 규칙 적용

def apply_rules(delta, F, S):
    """Δ 조각 (n, 3) int64에 규칙 10개를 적용해 후보 사실 키를 돌려준다.

    Semi-naive: 모든 결론은 전제 중 적어도 하나가 Δ에 속한다.
    Δ ⊆ F이므로 Join의 상대는 F 전체에서 찾는다 (Δ ⋈ F, F ⋈ Δ).
    """
    enc, T = F.codec.encode, S.TYPE
    s, p, o = delta[:, 0], delta[:, 1], delta[:, 2]
    is_type = p == T
    xs, cs = s[is_type], o[is_type]               # (x type C)
    out = []

    # cax-sco: (x type C), C ⊑ D  →  (x type D)
    ia, d = lookup(cs, S.sco)
    out.append(enc(xs[ia], T, d))

    # cls-int2: (x type C), C = ⊓ Ci  →  (x type Ci)
    ia, ci = lookup(cs, S.int2)
    out.append(enc(xs[ia], T, ci))

    # prp-spo1: (x P y), P ⊑ Q  →  (x Q y)
    ia, q = lookup(p, S.spo)
    out.append(enc(s[ia], q, o[ia]))

    # prp-dom / prp-rng: (x P y)  →  (x type C) / (y type C)
    ia, c = lookup(p, S.dom)
    out.append(enc(s[ia], T, c))
    ia, c = lookup(p, S.rng)
    out.append(enc(o[ia], T, c))

    # prp-inv1/2: (x P y), P inverseOf Q  →  (y Q x)
    ia, q = lookup(p, S.inv)
    out.append(enc(o[ia], q, s[ia]))

    # prp-trp: (x P y), (y P z)  →  (x P z)   [Join]
    for P in S.trans:
        m = p == P
        if not m.any():
            continue
        by_s, by_o = F.index[P]
        x, y = s[m], o[m]
        ia, z = lookup(y, by_s)                   # Δ가 왼쪽: (x P y)∈Δ, (y P z)∈F
        out.append(enc(x[ia], P, z))
        ia, w = lookup(x, by_o)                   # Δ가 오른쪽: (w P x)∈F, (x P y)∈Δ
        out.append(enc(w, P, y[ia]))

    # cls-svf1: (x P y), (y type D), R = ∃P.D  →  (x type R)   [Join]
    for P, D, R in S.svf:
        m = p == P                                # (x P y)∈Δ, (y type D)∈F
        if m.any():
            x, y = s[m], o[m]
            ok = F.contains(enc(y, T, D))
            out.append(enc(x[ok], T, R))
        m = cs == D                               # (y type D)∈Δ, (x P y)∈F
        if m.any():
            _, by_o = F.index[P]
            _, x = lookup(xs[m], by_o)
            out.append(enc(x, T, R))

    # cls-int1: (x type C1) ... (x type Cn), C = ⊓ Ci  →  (x type C)   [Join]
    ia, c = lookup(cs, S.int1)                    # Δ의 타입이 어떤 교집합의 멤버인 경우만
    if len(ia):
        x = xs[ia]
        ib, m = lookup(c, S.int2)                 # 후보 (x, C)마다 C의 멤버 전부
        has = F.contains(enc(x[ib], T, m))
        missing = np.bincount(ib, weights=(~has).astype(np.float64), minlength=len(c))
        ok = missing == 0
        out.append(enc(x[ok], T, c[ok]))

    return sorted_unique(np.concatenate(out)) if out else np.empty(0, np.int64)


# ---------------------------------------------------------------- Semi-naive 루프

def serial_evaluate(delta, F, S):
    """순차 규칙 적용: Δ 전체를 한 번에."""
    return apply_rules(delta, F, S)


def semi_naive(abox, S, codec, evaluate=serial_evaluate, verbose=False):
    """Semi-naive Evaluation.

    evaluate(delta, F, S) → 후보 키   (순차/병렬이 이 부분만 다르다)

    반환: F (폐포), 회차별 기록 리스트
    """
    t = time.perf_counter()
    keys = sorted_unique(codec.encode(abox[:, 0], abox[:, 1], abox[:, 2]))
    F = FactStore(codec, keys, S.join_preds)               # 2단계: 초기화
    delta = codec.decode(keys)                             # ΔF0 = F0
    stats = [{"phase": "init", "seconds": time.perf_counter() - t, "facts": len(keys)}]

    it = 0
    while len(delta):
        it += 1
        t0 = time.perf_counter()
        cand = evaluate(delta, F, S)                       # 3단계: 규칙 적용
        t1 = time.perf_counter()
        new = np.setdiff1d(sorted_unique(cand), F.keys, assume_unique=True)  # 4단계: 중복 제거
        t2 = time.perf_counter()
        if len(new):
            F.update(new)                                  # 5단계: 갱신
        t3 = time.perf_counter()
        rec = {"iter": it, "delta": len(delta), "candidates": len(cand), "new": len(new),
               "facts": len(F.keys), "t_eval": t1 - t0, "t_dedup": t2 - t1, "t_update": t3 - t2}
        stats.append(rec)
        if verbose:
            print(f"iter {it}: Δ={rec['delta']:,} cand={rec['candidates']:,} new={rec['new']:,} "
                  f"F={rec['facts']:,}  eval {rec['t_eval']:.3f}s dedup {rec['t_dedup']:.3f}s "
                  f"update {rec['t_update']:.3f}s")
        delta = codec.decode(new)                          # 6단계: 비었으면 종료
    return F, stats
