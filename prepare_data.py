#!/usr/bin/env python
"""0단계 전처리: LUBM 데이터(N-Triples)와 Univ-Bench 온톨로지를 정수 ID 배열로 바꾼다.

- 모든 용어(URI, 리터럴, 빈 노드)에 정수 ID를 붙인다 (Dictionary Encoding).
- 사실 하나 = (s, p, o) 정수 세 개. numpy int32 배열로 저장한다.
- 데이터의 중복 줄과 온톨로지 선언 줄(주어가 <>)은 제거한다.
- 측정 대상이 아닌 1회성 작업이다.

    python prepare_data.py data/lubm1/Universities.nt data/univ-bench.owl data/lubm1

출력 (출력 폴더):
    abox.npy   (N, 3) int32   인스턴스 사실 (데이터), 중복 제거
    tbox.npy   (M, 3) int32   온톨로지 문장
    terms.txt  ID → 용어 (줄 번호 = ID, 0부터)
    vocab.json 추론에 필요한 RDF/OWL 어휘의 ID (rdf:type 등)
    meta.json  개수와 소요 시간
"""
import sys
import os
import json
import time
from array import array

import numpy as np
import rdflib
from rdflib.compare import to_canonical_graph


RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
OWL = "http://www.w3.org/2002/07/owl#"

# 추론 코드가 ID로 찾아 쓰는 어휘. reasoner.py는 terms.txt 없이 이 ID만 본다.
VOCAB = {
    "type": RDF + "type",
    "first": RDF + "first",
    "rest": RDF + "rest",
    "nil": RDF + "nil",
    "subClassOf": RDFS + "subClassOf",
    "subPropertyOf": RDFS + "subPropertyOf",
    "domain": RDFS + "domain",
    "range": RDFS + "range",
    "inverseOf": OWL + "inverseOf",
    "TransitiveProperty": OWL + "TransitiveProperty",
    "intersectionOf": OWL + "intersectionOf",
    "onProperty": OWL + "onProperty",
    "someValuesFrom": OWL + "someValuesFrom",
}


class Dictionary:
    """용어 ↔ 정수 ID. 처음 본 용어에 다음 번호를 붙인다."""

    def __init__(self):
        self.ids = {}
        self.terms = []

    def encode(self, term):
        i = self.ids.get(term)
        if i is None:
            i = len(self.terms)
            self.ids[term] = i
            self.terms.append(term)
        return i


def read_ntriples(path):
    """N-Triples 한 줄을 (s, p, o) 문자열로 나눈다.

    주어와 술어에는 공백이 없으므로 앞의 두 칸만 자르고, 나머지에서 끝의 ' .'을 뗀다.
    리터럴 안에 공백이 있어도 목적어로 그대로 남는다.
    """
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            s, p, rest = line.split(" ", 2)
            o = rest[:-1].rstrip()          # 끝의 '.' 제거
            yield s, p, o


def encode_data(path, d):
    """데이터 파일 → (N, 3) int32 배열. 온톨로지 선언 줄(주어 <>)은 건너뛴다."""
    flat = array("i")
    n_lines = n_header = 0
    for s, p, o in read_ntriples(path):
        n_lines += 1
        if s == "<>":
            n_header += 1
            continue
        flat.extend((d.encode(s), d.encode(p), d.encode(o)))
    triples = np.frombuffer(flat, dtype=np.int32).reshape(-1, 3)
    return triples, n_lines, n_header


def encode_ontology(path, d):
    """온톨로지(RDF/XML) → (M, 3) int32 배열. 용어 표기는 N-Triples와 같은 n3 형식.

    rdflib는 문장 순서와 빈 노드 이름이 실행마다 달라 ID가 바뀐다.
    빈 노드 이름을 정규화하고 문장을 정렬해서, 실행할 때마다 같은 ID가 나오게 한다.
    """
    g = rdflib.Graph()
    g.parse(path, format="xml")
    g = to_canonical_graph(g)
    triples = sorted((s.n3(), p.n3(), o.n3()) for s, p, o in g)
    rows = [(d.encode(s), d.encode(p), d.encode(o)) for s, p, o in triples]
    return np.array(rows, dtype=np.int32).reshape(-1, 3)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    data_path, onto_path, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.perf_counter()
    d = Dictionary()

    # 온톨로지를 먼저 인코딩해서 스키마 용어가 작은 ID를 갖게 한다
    tbox = encode_ontology(onto_path, d)
    t1 = time.perf_counter()

    raw, n_lines, n_header = encode_data(data_path, d)
    abox = np.unique(raw, axis=0)                      # 중복 제거 (정렬도 됨)
    t2 = time.perf_counter()

    np.save(os.path.join(out_dir, "abox.npy"), abox)
    np.save(os.path.join(out_dir, "tbox.npy"), tbox)
    with open(os.path.join(out_dir, "terms.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(d.terms))
        f.write("\n")
    vocab = {name: d.ids.get(f"<{iri}>", -1) for name, iri in VOCAB.items()}
    with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2)
    t3 = time.perf_counter()

    meta = {
        "data_file": data_path,
        "ontology_file": onto_path,
        "data_lines": n_lines,
        "header_removed": n_header,
        "duplicates_removed": int(len(raw) - len(abox)),
        "abox_triples": int(len(abox)),
        "tbox_triples": int(len(tbox)),
        "terms": len(d.terms),
        "seconds": {
            "ontology": round(t1 - t0, 3),
            "data": round(t2 - t1, 3),
            "save": round(t3 - t2, 3),
            "total": round(t3 - t0, 3),
        },
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(json.dumps(meta, indent=2, ensure_ascii=False))
