#!/bin/bash -l
# (성공, 실패) 쌍 수집을 Slurm 으로 제출한다. array 0 = plan, 1 = decompose (각각 pro6000 1장).
# 기존 단일 샘플 데이터(/dataset/cot/generation/trajectory, 읽기 전용)를 ref 로 쓰고
# 반대 결과가 나오면 그 에피소드는 바로 끝낸다 — cot_pair.py 참고.
#
#   mkdir -p logs/cheoljin/pair                       # 리포 루트에서
#   PLAN_EPS=900 DEC_EPS=2900 sbatch generation/scripts/cot_pair.sbatch
#   # 이어서 더 돌릴 때는 에피소드 수만 늘려 같은 명령으로 제출 (끝난 에피소드는 건너뜀)
#
# 환경변수: PLAN_EPS, DEC_EPS(에피소드 수), MAX_DRAWS(기본 8), TEMP(기본 1.0),
#           NAME(기본 cheoljin), RUN(기본 pair) -> out/<NAME>/<RUN>/, logs/<NAME>/<RUN>/
#SBATCH --job-name=cot_pair
#SBATCH --partition=gpu
#SBATCH --gres=gpu:pro6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --array=0-1
#SBATCH --output=logs/cheoljin/pair/slurm_%A_%a.out

ROOT="${SLURM_SUBMIT_DIR:?리포 루트에서 sbatch 로 제출하세요}"
cd "$ROOT"
conda activate "${CONDA_ENV:-cot_llm}"
set -eo pipefail

# cot_llm 의 minigrid 는 다른 계정 경로에 editable 로 깔려 있어 못 읽는다 → 서브모듈을 쓴다.
export PYTHONPATH="$ROOT/generation/third_party/Minigrid${PYTHONPATH:+:$PYTHONPATH}"
# 계산 노드에 nvcc 가 없어 flashinfer 샘플러 JIT 빌드가 실패한다 → PyTorch 샘플러 사용.
export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HUB_OFFLINE=1            # 모델은 ~/.cache/huggingface 에 받아 둔 것을 쓴다

TASKS=(plan decompose)
EPS=("${PLAN_EPS:-900}" "${DEC_EPS:-2900}")
i=${SLURM_ARRAY_TASK_ID:-0}
task=${TASKS[$i]}
TEMP=${TEMP:-1.0}
OUT=out/${NAME:-cheoljin}/${RUN:-pair}
mkdir -p "$OUT"

echo "[pair] node=$(hostname) job=${SLURM_JOB_ID} task=$task eps=${EPS[$i]} max_draws=${MAX_DRAWS:-8} temp=$TEMP"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader

python generation/scripts/cot_pair.py --task "$task" --episodes "${EPS[$i]}" \
  --max-draws "${MAX_DRAWS:-8}" --temp "$TEMP" --out "$OUT/${task}_pair_t${TEMP}.jsonl"
