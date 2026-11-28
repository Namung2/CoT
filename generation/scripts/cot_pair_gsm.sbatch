#!/bin/bash -l
# GSM8K / GSM-Plus 의 (성공, 실패) 쌍 수집을 Slurm 으로 제출한다 — cot_pair.py 참고.
# array 0 = gsm8k, 1 = gsmplus (각각 pro6000 1장). ref 는 cot_GSM8K.py 가 greedy 로 뽑아 둔
# /dataset/cot/generation/trajectory/{gsm8k_test,gsmplus_test}.jsonl (읽기 전용).
#
# 파일럿 (쌍이 나와도 안 멈추고 다 뽑아서 K·temperature 를 정한다):
#   mkdir -p logs/cheoljin/gsm_pilot
#   PILOT=1 TEMPS="0.7 1.0 1.3" SAMPLE=300 MAX_DRAWS=16 RUN=gsm_pilot \
#     sbatch --output=logs/cheoljin/gsm_pilot/slurm_%A_%a.out generation/scripts/cot_pair_gsm.sbatch
#   python generation/scripts/pair_stats.py out/cheoljin/gsm_pilot/*.jsonl
#
# 본 실행 (조기 종료):
#   mkdir -p logs/cheoljin/gsm_pair
#   TEMPS="1.0" MAX_DRAWS=8 sbatch generation/scripts/cot_pair_gsm.sbatch
#
# 환경변수: TEMPS, MAX_DRAWS(기본 8), SAMPLE(무작위 N 문항만), EPISODES(앞에서 N), PILOT(1 이면 조기 종료 끔),
#           GSM8K_REF / GSMPLUS_REF(ref 파일 경로), NAME(기본 cheoljin), RUN(기본 gsm_pair)
#SBATCH --job-name=cot_pair_gsm
#SBATCH --partition=gpu
#SBATCH --gres=gpu:pro6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --array=0-1
#SBATCH --output=logs/cheoljin/gsm_pair/slurm_%A_%a.out

ROOT="${SLURM_SUBMIT_DIR:?리포 루트에서 sbatch 로 제출하세요}"
cd "$ROOT"
conda activate "${CONDA_ENV:-cot_llm}"
set -eo pipefail

# 계산 노드에 nvcc 가 없어 flashinfer 샘플러 JIT 빌드가 실패한다 → PyTorch 샘플러 사용.
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HUB_OFFLINE=1            # 모델은 ~/.cache/huggingface 에 받아 둔 것을 쓴다

TASKS=(gsm8k gsmplus)
REFS=("${GSM8K_REF:-/dataset/cot/generation/trajectory/gsm8k_test.jsonl}"
      "${GSMPLUS_REF:-/dataset/cot/generation/trajectory/gsmplus_test.jsonl}")
i=${SLURM_ARRAY_TASK_ID:-0}
task=${TASKS[$i]}
OUT=out/${NAME:-cheoljin}/${RUN:-gsm_pair}
mkdir -p "$OUT"

opts=(--task "$task" --ref "${REFS[$i]}" --max-draws "${MAX_DRAWS:-8}")
[ -n "${SAMPLE:-}" ]   && opts+=(--sample "$SAMPLE")
[ -n "${EPISODES:-}" ] && opts+=(--episodes "$EPISODES")
[ -n "${PILOT:-}" ]    && opts+=(--no-early-stop)

echo "[gsm] node=$(hostname) job=${SLURM_JOB_ID} task=$task temps=${TEMPS:-1.0} opts=${opts[*]}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader

for t in ${TEMPS:-1.0}; do
  echo "=== ${task} temp=$t  ($(date '+%F %T'))"
  python generation/scripts/cot_pair.py "${opts[@]}" --temp "$t" --out "$OUT/${task}_pair_t${t}.jsonl"
done
