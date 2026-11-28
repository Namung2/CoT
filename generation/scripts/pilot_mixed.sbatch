#!/bin/bash -l
# K 샘플 파일럿을 Slurm 으로 제출한다. array 0 = plan, 1 = decompose (각각 pro6000 1장).
# Qwen3-32B(bf16 약 65GB)는 pro6000 한 장에 올라가므로 tensor parallel 은 쓰지 않는다.
#
#   mkdir -p logs/cheoljin/pilot_mixed                 # 리포 루트에서
#   sbatch generation/scripts/pilot_mixed.sbatch
#   TEMPS="1.0" EPS=4 K=4 NAME=cheoljin_smoke sbatch --array=0-1 generation/scripts/pilot_mixed.sbatch
#   # 둘 다 끝난 뒤:
#   python generation/scripts/pilot_mixed.py out/cheoljin/pilot_mixed/*.jsonl
#
# 환경변수(TEMPS, EPS, K, NAME, EXTRA)는 pilot_mixed.sh 로 그대로 넘어간다.
#SBATCH --job-name=cot_pilot_mixed
#SBATCH --partition=gpu
#SBATCH --gres=gpu:pro6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --array=0-1
#SBATCH --output=logs/cheoljin/pilot_mixed/slurm_%A_%a.out

ROOT="${SLURM_SUBMIT_DIR:?리포 루트에서 sbatch 로 제출하세요}"
cd "$ROOT"
conda activate "${CONDA_ENV:-cot_llm}"
set -eo pipefail

# cot_llm 의 minigrid 는 다른 계정 경로에 editable 로 깔려 있어 못 읽는다 → 서브모듈을 쓴다.
export PYTHONPATH="$ROOT/generation/third_party/Minigrid${PYTHONPATH:+:$PYTHONPATH}"
# 계산 노드에 nvcc 가 없어 flashinfer 샘플러 JIT 빌드가 실패한다 → PyTorch 샘플러 사용.
export VLLM_USE_FLASHINFER_SAMPLER=0
# 모델은 로그인 노드에서 미리 받아 둔다 (~/.cache/huggingface).
export HF_HUB_OFFLINE=1

ALL_TASKS=(plan decompose)
export TASKS="${ALL_TASKS[${SLURM_ARRAY_TASK_ID:-0}]}"
export TP=1 SKIP_SUMMARY=1

echo "[pilot] node=$(hostname) job=${SLURM_JOB_ID} task=$TASKS temps=${TEMPS:-default} eps=${EPS:-default} k=${K:-default}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader

bash generation/scripts/pilot_mixed.sh
