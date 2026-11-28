#!/usr/bin/env bash
# K 샘플 파일럿: plan / decompose 를 temperature 별로 돌려 "같은 에피소드에서 성공·실패가
# 둘 다 나오는 비율"을 잰다. 결과로 본 실행의 K 와 temperature 를 정한다.
#
# K 는 크게 한 번만 뽑는다 — 더 작은 K 의 값은 pilot_mixed.py 가 뽑힌 샘플에서 계산한다.
# 중간에 죽어도 같은 명령으로 다시 실행하면 이어서 간다 (에피소드 단위 resume).
#
# GPU 는 Slurm 으로만 쓴다 — 직접 실행하지 말고 pilot_mixed.sbatch 로 제출할 것.
#
#   sbatch generation/scripts/pilot_mixed.sbatch
#   TEMPS="1.0 1.3" EPS=200 K=16 sbatch generation/scripts/pilot_mixed.sbatch
set -euo pipefail
cd "$(dirname "$0")/../.."

NAME=${NAME:-cheoljin}            # out/<이름>, logs/<이름> (change.md 협업규칙)
TEMPS=${TEMPS:-"0.7 1.0 1.3"}
TASKS=${TASKS:-"plan decompose"}
RUN=${RUN:-pilot_mixed}           # out/<이름>/<RUN>/ — 본 실행은 RUN=mixed_k8 처럼 따로 둔다
EPS=${EPS:-200}                   # 레벨당 에피소드 수
PLAN_EPS=${PLAN_EPS:-$EPS}        # 태스크별로 다르게 줄 때
DEC_EPS=${DEC_EPS:-$EPS}
# 기존 단일 샘플 데이터(plan_no_thinking / decompose_no_thinking)가 쓰는 레벨과 맞춘다.
PLAN_LEVELS=${PLAN_LEVELS:-"CustomBabyAI-GoToRedBall-Small-4Dists-v0"}
DEC_LEVELS=${DEC_LEVELS:-"BabyAI-GoTo-v0"}
K=${K:-16}                        # 에피소드당 샘플 수
TP=${TP:-2}                       # tensor parallel size = 쓸 GPU 수
EXTRA=${EXTRA:-}                  # 예: EXTRA="--thinking"

OUT=out/$NAME/$RUN
LOG=logs/$NAME/$RUN
mkdir -p "$OUT" "$LOG"

for task in $TASKS; do
  case $task in
    plan)      script=generation/scripts/cot_paln.py;      levels=$PLAN_LEVELS; eps=$PLAN_EPS ;;
    decompose) script=generation/scripts/cot_decompose.py; levels=$DEC_LEVELS;  eps=$DEC_EPS ;;
    *) echo "unknown task: $task" >&2; exit 1 ;;
  esac
  for t in $TEMPS; do
    tag=${task}_t${t}_n${K}
    echo "=== $tag  ($(date '+%F %T'))"
    # shellcheck disable=SC2086
    python "$script" --temp "$t" --n-samples "$K" --seeds "$eps" --tp "$TP" \
      --levels $levels \
      --out "$OUT/$tag.jsonl" $EXTRA 2>&1 | tee -a "$LOG/$tag.log"
  done
done

# 태스크를 Slurm array 로 나눠 돌릴 때는 SKIP_SUMMARY=1 로 두고 다 끝난 뒤 한 번만 분석한다.
if [ -z "${SKIP_SUMMARY:-}" ]; then
  python generation/scripts/pilot_mixed.py "$OUT"/*.jsonl --json "$OUT/summary.json" \
    | tee "$LOG/summary.txt"
fi
