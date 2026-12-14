#!/bin/bash
#SBATCH -J kg-reasoning
#SBATCH -c 34
#SBATCH --mem=64G
#SBATCH -o logs/%x-%j.out
#
# SICHPC 실험 전체 실행 (계획서 9절)
#   -c 34: 노드는 물리 코어 24개 × 하이퍼스레드 2. SLURM은 코어 단위(스레드 2개)로 배정하므로
#          34 = 물리 코어 17개 → 일꾼 16 + master 1이 각자 물리 코어를 쓴다.
#   mkdir -p logs && sbatch run.sh [data_dir] [out_dir]
#   로컬 점검: bash run.sh data/lubm1 /tmp/out "1 2"
#
# 순서: 환경 기록 → 정확성 확인(warm-up 겸) → 3회 반복 × (순차, p=1..16)
#       반복 회차 안에서 순차와 모든 p를 번갈아 실행해, 시간에 따른 노드 상태 변화가
#       특정 p에만 몰리지 않게 한다.
set -euo pipefail

DATA=${1:-data/lubm500}
OUT=${2:-results}
PROCS=${3:-"1 2 4 8 16"}
REPS=3

if command -v mamba >/dev/null && [ -z "${SKIP_ENV:-}" ]; then
  eval "$(mamba shell hook --shell bash)"
  mamba activate nohjongmin2026
fi
mkdir -p "$OUT"
{
  echo "date: $(date -Iseconds)"; echo "host: $(hostname)"; echo "job: ${SLURM_JOB_ID:-local}"
  echo "nproc: $(nproc 2>/dev/null || sysctl -n hw.ncpu)  (slurm cpus: ${SLURM_CPUS_PER_TASK:-?})"
  python -c "import os; print('affinity:', len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else 'n/a')"
  python --version; python -c "import numpy; print('numpy', numpy.__version__)"
  lscpu 2>/dev/null | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket|NUMA node\(s\)" || true
  free -g 2>/dev/null || true
  df -h /dev/shm 2>/dev/null || true
} > "$OUT/env.txt"
cat "$OUT/env.txt"
# nproc 등은 OMP_NUM_THREADS를 따르므로 환경 기록 뒤에 설정
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # numpy 내부 스레드 끔

MAXP=$(echo $PROCS | tr ' ' '\n' | sort -n | tail -1)
echo "== 정확성 확인 + warm-up (p=$MAXP, rep 0)"
python run_parallel.py "$DATA" --procs "$MAXP" --rep 0 --out "$OUT" --verify

for REP in $(seq 1 $REPS); do
  echo "== 반복 $REP/$REPS"
  python run_serial.py "$DATA" --rep "$REP" --out "$OUT"
  for P in $PROCS; do
    python run_parallel.py "$DATA" --procs "$P" --rep "$REP" --out "$OUT"
  done
done

echo "== 공유 메모리 잔여 확인"
echo "남은 세그먼트: $(ls /dev/shm 2>/dev/null | grep -c psm_ || true)"
echo "done: $(date -Iseconds)"
