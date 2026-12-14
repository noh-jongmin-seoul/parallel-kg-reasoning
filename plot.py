#!/usr/bin/env python
"""측정 결과 → 요약 표 + 보고서용 그래프 (계획서 9절).

    python plot.py results/            # results/runs.csv를 읽어 results/에 저장

출력
    summary.csv          순차·p별 중앙값 (전체·단계별 시간, Speedup, Efficiency)
    fig1_time.png        p별 실행 시간 (중앙값, 막대 = 최소~최대)
    fig2_speedup.png     Speedup: 전체 / 규칙 적용 구간, 이상적 선형, Amdahl 상한
    fig3_efficiency.png  Efficiency
    fig4_breakdown.png   단계별 시간 분해 (누적 막대)

rep 0(warm-up)은 제외하고 반복 측정의 중앙값을 쓴다.
"""
import os
import sys
import csv
import argparse
from collections import defaultdict
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ---------------------------------------------------------------- 스타일

KOREAN_FONTS = ["Apple SD Gothic Neo", "AppleGothic", "Malgun Gothic", "NanumGothic",
                "Nanum Gothic", "Noto Sans CJK KR", "Noto Sans KR"]
_have = {f.name for f in font_manager.fontManager.ttflist}
_font = next((f for f in KOREAN_FONTS if f in _have), None)
if _font is None:
    print("경고: 한글 글꼴이 없어 글자가 깨질 수 있습니다.", file=sys.stderr)

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # 고정 순서 (검증 통과)
REF = "#9c9c9c"                                                    # 기준선 (이상적·Amdahl·순차)

plt.rcParams.update({
    "font.family": [_font] if _font else ["DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2,
})

# ---------------------------------------------------------------- 데이터

NUM = ["total", "schema", "init", "pool_start", "eval", "share", "compute_sum", "dedup", "update"]


def load(path):
    """runs.csv → {(mode, p): [실행 dict, ...]} (warm-up 제외)."""
    groups = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["rep"]) == 0:
                continue
            groups[(r["mode"], int(r["procs"]))].append(
                {k: float(r[k]) if r.get(k) else 0.0 for k in NUM} | {"closure": int(r["closure"])})
    return groups


def summarize(groups):
    """순차·p별 중앙값과 최소·최대, Speedup, Efficiency."""
    if ("serial", 1) not in groups:
        sys.exit("runs.csv에 순차(serial) 측정이 없습니다.")
    ser = groups[("serial", 1)]
    t_ser = median(r["total"] for r in ser)
    eval_ser = median(r["eval"] for r in ser)
    closures = {r["closure"] for rs in groups.values() for r in rs}
    if len(closures) != 1:
        print(f"경고: 실행마다 폐포 크기가 다릅니다 {sorted(closures)}", file=sys.stderr)

    rows = []
    for (mode, p), rs in sorted(groups.items(), key=lambda kv: (kv[0][0] != "serial", kv[0][1])):
        row = {"mode": mode, "procs": p, "n": len(rs)}
        for k in NUM:
            row[k] = median(r[k] for r in rs)
        row["total_min"] = min(r["total"] for r in rs)
        row["total_max"] = max(r["total"] for r in rs)
        row["speedup"] = t_ser / row["total"]
        row["efficiency"] = row["speedup"] / p
        row["eval_speedup"] = eval_ser / row["eval"]
        rows.append(row)
    s = 1 - eval_ser / t_ser             # 병렬화하지 않는 구간 비율 (순차 측정 기준)
    return rows, t_ser, s


def write_summary(rows, path):
    fields = ["mode", "procs", "n", "total", "total_min", "total_max", "speedup", "efficiency",
              "eval_speedup"] + [k for k in NUM if k != "total"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


# ---------------------------------------------------------------- 그래프

def p_axis(ax, ps):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ps)
    ax.set_xticklabels([str(p) for p in ps])
    ax.minorticks_off()
    ax.set_xlabel("프로세스 수 p")
    ax.grid(axis="x", visible=False)


def fig_time(par, t_ser, out):
    ps = [r["procs"] for r in par]
    t = [r["total"] for r in par]
    err = [[r["total"] - r["total_min"] for r in par], [r["total_max"] - r["total"] for r in par]]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.axhline(t_ser, color=REF, lw=1.5, ls="--")
    ax.annotate(f"순차 {t_ser:.1f}초", (ps[-1], t_ser), textcoords="offset points", xytext=(0, 5),
                color=TEXT2, fontsize=9, ha="right", va="bottom")
    ax.errorbar(ps, t, yerr=err, color=SERIES[0], marker="o", ms=6, capsize=3, elinewidth=1)
    for p, v in zip(ps, t):
        ax.annotate(f"{v:.1f}", (p, v), textcoords="offset points", xytext=(6, 6), fontsize=8, color=TEXT)
    p_axis(ax, ps)
    ax.set_ylim(0, max(t_ser, max(r["total_max"] for r in par)) * 1.15)
    ax.set_ylabel("실행 시간 (초)")
    ax.set_title("p별 실행 시간 (중앙값, 막대 = 최소~최대)")
    fig.savefig(out)
    plt.close(fig)


def fig_speedup(par, s, out):
    ps = [r["procs"] for r in par]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ps, ps, color=REF, lw=1.5, ls="--", label="이상적 (선형)")
    ax.plot(ps, [1 / (s + (1 - s) / p) for p in ps], color=REF, lw=1.5, ls=":",
            label=f"Amdahl 상한 (순차 비율 s={s:.2f})")
    ax.plot(ps, [r["eval_speedup"] for r in par], color=SERIES[1], marker="s", ms=6,
            label="규칙 적용 구간")
    ax.plot(ps, [r["speedup"] for r in par], color=SERIES[0], marker="o", ms=6, label="전체")
    for r in par[-1:]:
        for key, c in (("speedup", SERIES[0]), ("eval_speedup", SERIES[1])):
            ax.annotate(f"{r[key]:.2f}×", (r["procs"], r[key]), textcoords="offset points",
                        xytext=(6, -3), fontsize=8, color=TEXT)
    p_axis(ax, ps)
    ax.set_yscale("log", base=2)
    ax.set_yticks(ps)
    ax.set_yticklabels([str(p) for p in ps])
    ax.minorticks_off()
    ax.set_ylabel("Speedup (순차 대비, 배)")
    ax.set_title("Speedup")
    ax.legend(loc="upper left")
    fig.savefig(out)
    plt.close(fig)


def fig_efficiency(par, out):
    ps = [r["procs"] for r in par]
    e = [r["efficiency"] for r in par]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.axhline(1.0, color=REF, lw=1.5, ls="--")
    ax.plot(ps, e, color=SERIES[0], marker="o", ms=6)
    for p, v in zip(ps, e):
        ax.annotate(f"{v:.2f}", (p, v), textcoords="offset points", xytext=(6, 6), fontsize=8, color=TEXT)
    p_axis(ax, ps)
    ax.set_ylim(0, max(1.0, max(e)) * 1.2)
    ax.set_ylabel("Efficiency = Speedup / p")
    ax.set_title("병렬 효율")
    fig.savefig(out)
    plt.close(fig)


def fig_breakdown(rows, out):
    parts = [("eval", "규칙 적용 (병렬)"), ("dedup", "중복 제거 (순차)"), ("update", "갱신 (순차)"),
             ("init", "초기화 (순차)"), ("other", "기타 (스키마·일꾼 시작)")]
    labels = ["순차" if r["mode"] == "serial" else f"p={r['procs']}" for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = range(len(rows))
    bottom = [0.0] * len(rows)
    for (key, name), color in zip(parts, SERIES):
        vals = [(r["schema"] + r["pool_start"]) if key == "other" else r[key] for r in rows]
        ax.bar(x, vals, bottom=bottom, width=0.6, color=color, label=name,
               edgecolor="white", linewidth=1)          # 조각 사이 흰 간격
        bottom = [b + v for b, v in zip(bottom, vals)]
    for i, (r, b) in enumerate(zip(rows, bottom)):
        ax.text(i, b, f"{r['total']:.1f}초", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("시간 (초, 중앙값)")
    ax.set_title("단계별 시간 분해")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------- main

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result_dir")
    ap.add_argument("--out", help="그림 저장 폴더 (기본: result_dir)")
    args = ap.parse_args()
    out = args.out or args.result_dir
    os.makedirs(out, exist_ok=True)

    rows, t_ser, s = summarize(load(os.path.join(args.result_dir, "runs.csv")))
    par = [r for r in rows if r["mode"] == "parallel"]
    write_summary(rows, os.path.join(out, "summary.csv"))
    fig_time(par, t_ser, os.path.join(out, "fig1_time.png"))
    fig_speedup(par, s, os.path.join(out, "fig2_speedup.png"))
    fig_efficiency(par, os.path.join(out, "fig3_efficiency.png"))
    fig_breakdown(rows, os.path.join(out, "fig4_breakdown.png"))

    print(f"{'':8}{'n':>3}{'전체(초)':>10}{'Speedup':>9}{'효율':>7}{'규칙적용 S':>11}")
    for r in rows:
        name = "순차" if r["mode"] == "serial" else f"p={r['procs']}"
        print(f"{name:8}{r['n']:>3}{r['total']:>10.2f}{r['speedup']:>9.2f}"
              f"{r['efficiency']:>7.2f}{r['eval_speedup']:>11.2f}")
    print(f"순차 비율 s = {s:.3f} → Amdahl 상한 1/s = {1 / s:.2f}배")
    print(f"저장: {out}")
