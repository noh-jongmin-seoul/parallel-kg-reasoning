#!/usr/bin/env python
"""측정 결과 → 요약 표 + 보고서용 그래프 (계획서 9절).

    python plot.py results/            # results/runs.csv를 읽어 results/에 저장
    python plot.py results/ --slide --out report/figs   # 발표 장표용 그림 (fig2·4·5·6)

출력
    summary.csv          순차·p별 중앙값 (전체·단계별 시간, Speedup, Efficiency)
    fig1_time.png        p별 실행 시간 (중앙값, 막대 = 최소~최대)
    fig2_speedup.png     Speedup: 전체 / 규칙 적용 구간, 이상적 선형, Amdahl 상한
    fig3_efficiency.png  Efficiency
    fig4_breakdown.png   단계별 시간 분해 (누적 막대)
    fig5_delta.png       회차별 Δ와 F의 크기 (iters.csv가 있을 때)
    fig6_contention.png  Worker 계산 시간의 합 (p=1 수준 대비 늘어난 시간)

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

SLIDE = False
FIGSIZE = {"time": (6, 4), "speedup": (6, 4), "efficiency": (6, 4), "breakdown": (7, 4.2), "delta": (6, 4),
           "contention": (6, 4)}


def use_slide_style():
    """발표 장표용 스타일: 장표의 색·글꼴, 그림 안 제목 없음, 장표 블록 비율에 맞춘 크기.

    색은 장표 규칙을 따른다: 파랑 = 병렬로 줄어드는 것, 빨강 = 병목, 회색 = 순차·기준.
    """
    global SLIDE, TEXT, TEXT2, GRID, SERIES, REF
    SLIDE = True
    TEXT, TEXT2, GRID = "#1F1F1F", "#595959", "#E8EBEF"
    SERIES = ["#2F55C7", "#595959", "#C00000"]       # 강조(파랑), 보조(짙은 회색), 병목(빨강)
    REF = "#7F8894"
    # 장표 글꼴(Pretendard)이 설치돼 있으면 등록해서 쓴다 (matplotlib 글꼴 캐시에 없을 수 있음)
    import glob
    for d in ("~/Library/Fonts", "/Library/Fonts", "~/.fonts", "/usr/share/fonts"):
        for path in glob.glob(os.path.join(os.path.expanduser(d), "**", "Pretendard-*.otf"), recursive=True):
            font_manager.fontManager.addfont(path)
    have = {f.name for f in font_manager.fontManager.ttflist}
    font = "Pretendard" if "Pretendard" in have else _font
    plt.rcParams.update({
        "font.family": [font] if font else ["DejaVu Sans"], "font.size": 11.5,
        "savefig.dpi": 300, "savefig.bbox": "standard",
        "axes.edgecolor": "#9CA5B2", "axes.labelcolor": TEXT2, "axes.labelsize": 11.5,
        "grid.color": GRID, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10.5, "lines.linewidth": 2.2,
        "text.color": TEXT,
    })
    # 장표 블록(가로 × 3.2in)에 1.35배로 맞춤 → 장표에 넣으면 글자가 약 8.5pt
    FIGSIZE.update(speedup=(6.2, 4.3), breakdown=(7.15, 4.3), delta=(5.8, 4.3), contention=(7.15, 4.3))


def set_title(ax, text):
    if not SLIDE:                     # 장표에서는 블록 헤더가 제목 역할
        ax.set_title(text)


def finish(fig, out):
    if SLIDE:
        fig.tight_layout(pad=0.4)
    fig.savefig(out)
    plt.close(fig)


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
    fig, ax = plt.subplots(figsize=FIGSIZE["time"])
    ax.axhline(t_ser, color=REF, lw=1.5, ls="--")
    ax.annotate(f"순차 {t_ser:.1f}초", (ps[-1], t_ser), textcoords="offset points", xytext=(0, 5),
                color=TEXT2, fontsize=9, ha="right", va="bottom")
    ax.errorbar(ps, t, yerr=err, color=SERIES[0], marker="o", ms=6, capsize=3, elinewidth=1)
    for p, v in zip(ps, t):
        ax.annotate(f"{v:.1f}", (p, v), textcoords="offset points", xytext=(6, 6), fontsize=8, color=TEXT)
    p_axis(ax, ps)
    ax.set_ylim(0, max(t_ser, max(r["total_max"] for r in par)) * 1.15)
    ax.set_ylabel("실행 시간 (초)")
    set_title(ax, "p별 실행 시간 (중앙값, 막대 = 최소~최대)")
    finish(fig, out)


def fig_speedup(par, s, out):
    ps = [r["procs"] for r in par]
    fig, ax = plt.subplots(figsize=FIGSIZE["speedup"])
    ax.plot(ps, ps, color=REF, lw=1.5, ls="--", label="이상적 (선형)")
    ax.plot(ps, [1 / (s + (1 - s) / p) for p in ps], color=REF, lw=1.5, ls=":",
            label=f"Amdahl 상한 (순차 비율 s={s:.2f})")
    ax.plot(ps, [r["eval_speedup"] for r in par], color=SERIES[1], marker="s", ms=6,
            label="규칙 적용 구간")
    ax.plot(ps, [r["speedup"] for r in par], color=SERIES[0], marker="o", ms=7 if SLIDE else 6,
            label="전체", zorder=3)
    for r in par[-1:]:
        for key, c in (("speedup", SERIES[0]), ("eval_speedup", SERIES[1])):
            ax.annotate(f"{r[key]:.2f}×", (r["procs"], r[key]), textcoords="offset points",
                        xytext=(7, -4), fontsize=11 if SLIDE else 8, color=TEXT,
                        fontweight="bold" if SLIDE else "normal")
    if SLIDE:
        ax.set_xlim(ps[0] / 1.12, ps[-1] * 1.45)     # 오른쪽 끝 값 라벨 자리
    p_axis(ax, ps)
    ax.set_yscale("log", base=2)
    ax.set_yticks(ps)
    ax.set_yticklabels([str(p) for p in ps])
    ax.minorticks_off()
    if SLIDE:
        ax.set_ylim(0.9, ps[-1] * 1.12)
    ax.set_ylabel("Speedup (순차 대비, 배)")
    set_title(ax, "Speedup")
    ax.legend(loc="upper left")
    finish(fig, out)


def fig_efficiency(par, out):
    ps = [r["procs"] for r in par]
    e = [r["efficiency"] for r in par]
    fig, ax = plt.subplots(figsize=FIGSIZE["efficiency"])
    ax.axhline(1.0, color=REF, lw=1.5, ls="--")
    ax.plot(ps, e, color=SERIES[0], marker="o", ms=6)
    for p, v in zip(ps, e):
        ax.annotate(f"{v:.2f}", (p, v), textcoords="offset points", xytext=(6, 6), fontsize=8, color=TEXT)
    p_axis(ax, ps)
    ax.set_ylim(0, max(1.0, max(e)) * 1.2)
    ax.set_ylabel("Efficiency = Speedup / p")
    set_title(ax, "병렬 효율")
    finish(fig, out)


def fig_breakdown(rows, out):
    parts = [("eval", "규칙 적용 (병렬)"), ("dedup", "중복 제거 (순차)"), ("update", "갱신 (순차)"),
             ("init", "초기화 (순차)"), ("other", "기타 (스키마·worker 시작)")]
    colors = SERIES
    if SLIDE:
        # 장표용: 메시지(줄어드는 것 vs 줄지 않는 것)에 맞춰 세 묶음으로, 순차 구간을 바닥에
        parts = [("seq", "순차 구간 (초기화 · 중복 제거 · 갱신)"), ("share", "Shared Memory 복사"),
                 ("compute", "규칙 계산 (병렬)")]
        colors = [REF, SERIES[2], SERIES[0]]

    def value(r, key):
        if key == "other":
            return r["schema"] + r["pool_start"]
        if key == "seq":
            return r["schema"] + r["pool_start"] + r["init"] + r["dedup"] + r["update"]
        if key == "compute":
            return r["eval"] - r["share"]
        return r[key]

    labels = ["순차" if r["mode"] == "serial" else f"p={r['procs']}" for r in rows]
    fig, ax = plt.subplots(figsize=FIGSIZE["breakdown"])
    x = range(len(rows))
    bottom = [0.0] * len(rows)
    for (key, name), color in zip(parts, colors):
        vals = [value(r, key) for r in rows]
        ax.bar(x, vals, bottom=bottom, width=0.6, color=color, label=name,
               edgecolor="white", linewidth=1)          # 조각 사이 흰 간격
        bottom = [b + v for b, v in zip(bottom, vals)]
    for i, (r, b) in enumerate(zip(rows, bottom)):
        ax.text(i, b + (0.6 if SLIDE else 0), f"{r['total']:.1f}초", ha="center", va="bottom",
                fontsize=11 if SLIDE else 8, color=TEXT, fontweight="bold" if SLIDE else "normal")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("시간 (초, 중앙값)")
    set_title(ax, "단계별 시간 분해")
    if SLIDE:
        ax.set_ylim(0, max(bottom) * 1.12)
        ax.legend(loc="upper right", handlelength=1.2)
    else:
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    finish(fig, out)


def fig_contention(par, out):
    """Worker 계산 시간의 합. 일의 양은 같으므로 경쟁이 없다면 p와 무관하게 p=1 수준이어야 한다."""
    ps = [r["procs"] for r in par]
    total = [r["compute_sum"] for r in par]
    base = total[0]                                   # p=1: 혼자 돌 때 걸리는 시간
    extra = [max(0.0, t - base) for t in total]
    c_base, c_extra = (SERIES[0], SERIES[2]) if SLIDE else (SERIES[0], SERIES[1])
    fig, ax = plt.subplots(figsize=FIGSIZE["contention"])
    x = range(len(ps))
    ax.bar(x, [min(t, base) for t in total], width=0.6, color=c_base, edgecolor="white", linewidth=1,
           label=f"혼자 돌 때의 계산 시간 (p=1, {base:.1f}초)")
    ax.bar(x, extra, bottom=[base] * len(ps), width=0.6, color=c_extra, edgecolor="white", linewidth=1,
           label="동시에 돌려서 늘어난 시간")
    ax.axhline(base, color=REF, linestyle="--", linewidth=1.2, zorder=3)
    for i, t in enumerate(total):
        text = f"{t:.1f}초" if i == 0 else f"{t:.1f}초 ({t / base:.2f}배)"
        ax.text(i, t + max(total) * 0.015, text, ha="center", va="bottom",
                fontsize=11 if SLIDE else 8, color=TEXT, fontweight="bold" if SLIDE else "normal")
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"p={p}" for p in ps])
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(total) * 1.22)
    ax.set_ylabel("Worker 계산 시간의 합 (초, 중앙값)")
    set_title(ax, "Worker 계산 시간의 합")
    ax.legend(loc="upper left", handlelength=1.2)
    finish(fig, out)


def fig_delta(iters_path, out):
    """회차별 Δ(병렬로 나누는 일)와 회차 시작 시점의 F(나누지 못하는 일) 크기."""
    with open(iters_path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == "serial" and int(r["rep"]) == 1]
    if not rows:
        return
    it = [int(r["iter"]) for r in rows]
    delta = [int(r["delta"]) / 1e6 for r in rows]
    facts = [(int(r["facts"]) - int(r["new"])) / 1e6 for r in rows]
    fig, ax = plt.subplots(figsize=FIGSIZE["delta"])
    w = 0.38
    x = range(len(it))
    b1 = ax.bar([i - w / 2 for i in x], delta, width=w, color=SERIES[0], label="Δ (이번 회차에 처리할 사실)",
                edgecolor="white", linewidth=1)
    b2 = ax.bar([i + w / 2 for i in x], facts, width=w, color=REF, label="F (전체 사실, 회차 시작 시점)",
                edgecolor="white", linewidth=1)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.1f}",
                    ha="center", va="bottom", fontsize=10.5 if SLIDE else 8, color=TEXT)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{i}회차" for i in it])
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(facts) * 1.38)
    ax.set_ylabel("사실 수 (백만 개)")
    set_title(ax, "회차별 Δ와 F의 크기")
    ax.legend(loc="upper left", ncol=1)
    finish(fig, out)


# ---------------------------------------------------------------- main

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result_dir")
    ap.add_argument("--out", help="그림 저장 폴더 (기본: result_dir)")
    ap.add_argument("--slide", action="store_true", help="발표 장표용 스타일로 fig2·4·5·6만 저장 (--out 필수)")
    args = ap.parse_args()
    if args.slide and not args.out:
        ap.error("--slide는 보고서용 그림을 덮어쓰지 않도록 --out과 함께 써야 합니다.")
    out = args.out or args.result_dir
    os.makedirs(out, exist_ok=True)

    rows, t_ser, s = summarize(load(os.path.join(args.result_dir, "runs.csv")))
    par = [r for r in rows if r["mode"] == "parallel"]
    if args.slide:
        use_slide_style()
        fig_speedup(par, s, os.path.join(out, "fig2_speedup.png"))
        fig_breakdown(rows, os.path.join(out, "fig4_breakdown.png"))
        fig_delta(os.path.join(args.result_dir, "iters.csv"), os.path.join(out, "fig5_delta.png"))
        fig_contention(par, os.path.join(out, "fig6_contention.png"))
        print(f"저장: {out}")
        sys.exit(0)
    write_summary(rows, os.path.join(out, "summary.csv"))
    fig_time(par, t_ser, os.path.join(out, "fig1_time.png"))
    fig_speedup(par, s, os.path.join(out, "fig2_speedup.png"))
    fig_efficiency(par, os.path.join(out, "fig3_efficiency.png"))
    fig_breakdown(rows, os.path.join(out, "fig4_breakdown.png"))
    fig_contention(par, os.path.join(out, "fig6_contention.png"))
    iters_path = os.path.join(args.result_dir, "iters.csv")
    if os.path.exists(iters_path):
        fig_delta(iters_path, os.path.join(out, "fig5_delta.png"))

    print(f"{'':8}{'n':>3}{'전체(초)':>10}{'Speedup':>9}{'효율':>7}{'규칙적용 S':>11}")
    for r in rows:
        name = "순차" if r["mode"] == "serial" else f"p={r['procs']}"
        print(f"{name:8}{r['n']:>3}{r['total']:>10.2f}{r['speedup']:>9.2f}"
              f"{r['efficiency']:>7.2f}{r['eval_speedup']:>11.2f}")
    print(f"순차 비율 s = {s:.3f} → Amdahl 상한 1/s = {1 / s:.2f}배")
    print(f"저장: {out}")
