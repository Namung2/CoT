#!/bin/bash -l
# (성공, 실패) 쌍 수집 (gen_pair.py) 을 Qwen3-32B 가 아닌 다른 모델로 돌린다. gen_pair.py 는 팀원(cheoljin) 것 그대로이고
# 모델, ref 파일, 출력 폴더만 바꾼다. ref 는 gpu_call/gen.sbatch 로 먼저 만들어 둔 같은 모델의 단일 샘플 궤적이다.
#
#   ref   generation/trajectory/<TAG>/plan_no_thinking.jsonl | decompose_no_thinking.jsonl | gsm8k_test.jsonl | gsmplus_test.jsonl
#   출력  generation/trajectory/<TAG>/pair/<TASK>_pair_t<temperature>.jsonl
#   로그  logs/namung/<TAG>/pair_<job>.out
#
# Qwen3 본 실행 (cot_pair.sbatch, 2026-11-23) 과 같은 기본값:
#   BabyAI  temperature 1.0, 에피소드당 최대 8번 (MAX_DRAWS), 반대 결과가 나오면 그 에피소드는 끝 (조기 종료),
#           plan 은 앞에서 4,500 에피소드, decompose 는 앞에서 2,900 에피소드.
#   GSM     Qwen3 는 파일럿만 있다 (무작위 500 문항, 16번 전부, temperature 0.7 / 1.0 / 1.3 → cot_pair_gsm.sbatch 주석).
#           본 실행 설정이 정해져 있지 않으므로 EPISODES 나 SAMPLE 을 직접 줘야 한다.
#
#   mkdir -p logs/namung/llama3.1-8b                                              # 리포 루트에서
#   TASK=plan      sbatch generation/scripts/gpu_call/gen_pair.sbatch
#   TASK=decompose sbatch generation/scripts/gpu_call/gen_pair.sbatch
#   TASK=gsm8k SAMPLE=500 sbatch generation/scripts/gpu_call/gen_pair.sbatch           # 무작위 500 문항
#   PILOT=1 MAX_DRAWS=16 SAMPLE=500 TEMPS="0.7 1.0 1.3" TASK=gsm8k sbatch generation/scripts/gpu_call/gen_pair.sbatch   # Qwen3 GSM 파일럿과 같은 설정
#   # 중간에 죽어도 같은 명령으로 다시 제출하면 에피소드별로 뽑던 횟수부터 이어서 간다.
#
# 환경변수: TASK (plan | decompose | gsm8k | gsmplus), MODEL (기본 meta-llama/Llama-3.1-8B-Instruct), TAG (기본 llama3.1-8b),
#           TEMPS (기본 "1.0". 여러 개를 주면 temperature 마다 파일을 따로 쓴다), MAX_DRAWS (기본 8), EPISODES (앞에서 N 개. plan 4500, decompose 2900 이 기본), SAMPLE (무작위 N 개),
#           SEED_START (이 env_seed 부터 EPISODES 개. 한 task 를 여러 GPU 로 나눌 때 SUFFIX 로 출력 파일도 나눈다),
#           PILOT (1 이면 조기 종료 끔), REF (ref 파일 경로를 직접 줄 때), SUFFIX (출력 파일 이름에 붙일 말. 예: gsm8k train 은
#           REF=generation/trajectory/<TAG>/gsm8k_train.jsonl SUFFIX=_train → gsm8k_train_pair_t<temperature>.jsonl), TP (GPU 수, 기본 1),
#           CONDA_ENV (기본 cot_llm313), OFFLINE (기본 1: 받아 둔 모델을 쓴다).
#SBATCH --job-name=gen_pair
#SBATCH --partition=gpu
#SBATCH --gres=gpu:pro6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --output=logs/namung/llama3.1-8b/pair_%j.out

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
TASK=${TASK:?TASK=plan|decompose|gsm8k|gsmplus}
TEMPS=${TEMPS:-${TEMP:-1.0}}
DIR=generation/trajectory/$TAG

case "$TASK" in
  plan)      REF=${REF:-$DIR/plan_no_thinking.jsonl};      EPISODES=${EPISODES:-4500} ;;
  decompose) REF=${REF:-$DIR/decompose_no_thinking.jsonl}; EPISODES=${EPISODES:-2900} ;;
  gsm8k)     REF=${REF:-$DIR/gsm8k_test.jsonl} ;;
  gsmplus)   REF=${REF:-$DIR/gsmplus_test.jsonl} ;;
  *) echo "unknown TASK=$TASK"; exit 2 ;;
esac
[ -f "$REF" ] || { echo "ref 파일이 없다: $REF  (먼저 gpu_call/gen.sbatch 로 만든다)"; exit 2; }
if [ -z "${EPISODES:-}" ] && [ -z "${SAMPLE:-}" ]; then echo "GSM 은 EPISODES 나 SAMPLE 을 줘야 한다"; exit 2; fi

OUT=$DIR/pair
mkdir -p "$OUT"
opts=(--task "$TASK" --model "$MODEL" --ref "$REF" --max-draws "${MAX_DRAWS:-8}" --tp "${TP:-1}")
[ -n "${EPISODES:-}" ] && opts+=(--episodes "$EPISODES")
[ -n "${SAMPLE:-}" ]   && opts+=(--sample "$SAMPLE")
[ -n "${SEED_START:-}" ] && opts+=(--seed-start "$SEED_START")
[ -n "${PILOT:-}" ]    && opts+=(--no-early-stop)

echo "[pair_model] node=$(hostname) job=${SLURM_JOB_ID} tag=$TAG temps=$TEMPS opts=${opts[*]}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader

for t in $TEMPS; do
  echo "=== ${TASK} temp=$t  ($(date '+%F %T'))"
  python generation/scripts/gen_pair.py "${opts[@]}" --temp "$t" --out "$OUT/${TASK}${SUFFIX:-}_pair_t${t}.jsonl"
done
