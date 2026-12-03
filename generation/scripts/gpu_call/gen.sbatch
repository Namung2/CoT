#!/bin/bash -l
# CoT 궤적을 Qwen3-32B 가 아닌 다른 모델로 생성한다. 기존 생성 스크립트 (gsm_gen/gen.py, plan_gen/gen.py, decompose_gen/gen.py) 를
# 그대로 쓰고 모델, temperature, 출력 폴더만 바꾼다. 출력을 모델별 폴더에 따로 써서 기존 Qwen3 궤적을 덮어쓰지 않는다.
#
#   출력  generation/trajectory/<TAG>/gsm8k_<SPLIT>.jsonl | gsmplus_<SPLIT>.jsonl | plan_no_thinking.jsonl | decompose_no_thinking.jsonl
#         (파일 이름은 Qwen3 때와 같다 → extract.py 에서 --data-dir generation/trajectory/<TAG> --model <MODEL> 로 읽는다)
#   로그  logs/namung/<TAG>/slurm_<job>.out
#
#   mkdir -p logs/namung/llama3.1-8b                                   # 리포 루트에서 (로그 폴더는 제출 전에 있어야 한다)
#   TASK=gsm8k SPLIT=test  sbatch generation/scripts/gpu_call/gen.sbatch
#   TASK=gsm8k SPLIT=train sbatch generation/scripts/gpu_call/gen.sbatch
#   TASK=gsmplus SPLIT=test sbatch generation/scripts/gpu_call/gen.sbatch
#   TASK=plan      sbatch generation/scripts/gpu_call/gen.sbatch          # CustomBabyAI-GoToRedBall-Small-4Dists-v0, 20,000 에피소드
#   TASK=decompose sbatch generation/scripts/gpu_call/gen.sbatch          # BabyAI-GoTo-v0, 20,000 에피소드
#   LIMIT=200 TASK=plan sbatch generation/scripts/gpu_call/gen.sbatch     # 소량 확인 (gsm: 앞에서 N 문항, BabyAI: 에피소드 N 개)
#   # 끝난 문항·에피소드는 건너뛴다 (각 스크립트가 출력 파일을 보고 이어서 쓴다).
#
# 환경변수: TASK (gsm8k | gsmplus | plan | decompose), SPLIT (gsm8k: train|test, gsmplus: test|testmini),
#           MODEL (기본 meta-llama/Llama-3.1-8B-Instruct), TAG (기본 llama3.1-8b; 출력·로그 폴더 이름),
#           TEMP (기본값은 Qwen3 때와 같다: gsm8k, gsmplus 는 0 (greedy), plan, decompose 는 1.0.
#                 여기서 만든 에피소드당 샘플 하나가 (성공, 실패) 쌍 수집 gen_pair.py 의 ref 가 된다),
#           LIMIT, EPISODES (BabyAI 에피소드 수, 기본 20000 = Qwen3 때와 같은 수), TP (GPU 수, 기본 1),
#           CONDA_ENV (기본 cot_llm313: vllm + datasets 가 같이 있는 환경),
#           OFFLINE (기본 1: ~/.cache/huggingface 에 받아 둔 모델·데이터셋을 쓴다. 새로 받아야 하면 0).
# 다른 TAG 를 쓰면 로그 폴더도 맞춰 준다:  sbatch --output=logs/namung/<TAG>/slurm_%j.out ...
#SBATCH --job-name=gen
#SBATCH --partition=gpu
#SBATCH --gres=gpu:pro6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/namung/llama3.1-8b/slurm_%j.out

ROOT="${SLURM_SUBMIT_DIR:?리포 루트에서 sbatch 로 제출하세요}"
cd "$ROOT"
conda activate "${CONDA_ENV:-cot_llm313}"
set -eo pipefail

# BabyAI: 서브모듈의 minigrid 를 쓴다 (cot_pair.sbatch 와 같다).
export PYTHONPATH="$ROOT/generation/third_party/Minigrid${PYTHONPATH:+:$PYTHONPATH}"
# 계산 노드에 nvcc 가 없어 flashinfer 샘플러 JIT 빌드가 실패한다 → PyTorch 샘플러 사용.
export VLLM_USE_FLASHINFER_SAMPLER=0
if [ "${OFFLINE:-1}" = "1" ]; then export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1; fi

MODEL=${MODEL:-meta-llama/Llama-3.1-8B-Instruct}
TAG=${TAG:-llama3.1-8b}
TASK=${TASK:?TASK=gsm8k|gsmplus|plan|decompose}
case "$TASK" in gsm8k|gsmplus) TEMP=${TEMP:-0} ;; *) TEMP=${TEMP:-1.0} ;; esac
DIR=generation/trajectory/$TAG
mkdir -p "$DIR"

echo "[gen] node=$(hostname) job=${SLURM_JOB_ID} model=$MODEL tag=$TAG task=$TASK split=${SPLIT:-} temp=$TEMP limit=${LIMIT:-all}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader

case "$TASK" in
  gsm8k|gsmplus)
    SPLIT=${SPLIT:-test}
    python generation/scripts/gsm_gen/gen.py --model "$MODEL" --dataset "$TASK" --split "$SPLIT" --temp "$TEMP" \
      --tp "${TP:-1}" --out "$DIR/${TASK}_${SPLIT}.jsonl" ${LIMIT:+--limit "$LIMIT"} ;;
  plan)
    python generation/scripts/plan_gen/gen.py --model "$MODEL" --levels CustomBabyAI-GoToRedBall-Small-4Dists-v0 \
      --seeds "${LIMIT:-${EPISODES:-20000}}" --temp "$TEMP" --tp "${TP:-1}" --out "$DIR/plan_no_thinking.jsonl" ;;
  decompose)
    python generation/scripts/decompose_gen/gen.py --model "$MODEL" --levels BabyAI-GoTo-v0 \
      --seeds "${LIMIT:-${EPISODES:-20000}}" --temp "$TEMP" --tp "${TP:-1}" --out "$DIR/decompose_no_thinking.jsonl" ;;
  *) echo "unknown TASK=$TASK"; exit 2 ;;
esac
