"""GSM8K CoT 궤적 수집 — Sun et al. (ACL 2026) 프롬프트 재현 (Qwen3 + vLLM).

논문 설정 중 그대로 따르는 것:
  - 프롬프트 본문: src/utils.py format_prompt(template="cot") 문자열 그대로
  - 데이터: openai/gsm8k (config "main"), train 7,473 / test 1,319
  - greedy (temperature=0), max_new_tokens=512
    (--temp 를 0 보다 크게 주면 sampling 으로 바뀐다. 기본값 0 이 논문 설정이고 기존 Qwen3 궤적도 0 이다.
     temperature 가 다른 run 은 --out 으로 파일을 나눈다. 한 파일에 섞이면 중단한다.)
  - 답 추출: "####" 뒤 숫자, gold 도 GSM8K answer 필드의 "####" 뒤

논문과 다른 것 (의도된 차이):
  - 논문은 Llama 를 raw completion 으로 돌렸다 (chat template 없음).
    우리는 Qwen3 이므로 이 프롬프트를 user 메시지로 chat template 안에 넣는다.
    기존 cot_*.py 와 같은 방식이라 extract.py 의 render_prompt 가 그대로 맞는다.
  - prompt_token_ids / output_token_ids 를 저장한다 (논문은 메모리로 넘김).
    추출 때 텍스트를 거치지 않으므로 .strip() 과 재토크나이즈 문제가 없다.
  - step 수는 고정하지 않는다 (논문도 섞어서 씀. Instruct 평균 4.5 step).

출력: generation/trajectory/gsm8k_{split}.jsonl
  extract.py 에서 --task gsm8k --level gsm8k-{split} --mode {split} 로 읽는다.
  TERMINAL_PAT 에 "gsm8k": re.compile(r"####") 를 추가해야 한다.

    python generation/scripts/gsm_gen/gen.py --split test
    python generation/scripts/gsm_gen/gen.py --split train --tp 2

GSM-Plus (--dataset gsmplus, split test|testmini): 같은 프롬프트·greedy 로 생성한다.
  출력 generation/trajectory/gsmplus_{split}.jsonl, 행에 perturbation_type / seed_question 이 추가된다.
  extract.py 에서 --task gsmplus --level gsmplus-{split} --mode {split} 로 읽는다.

    python generation/scripts/gsm_gen/gen.py --dataset gsmplus --split test --tp 2
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TRAJ_DIR = ROOT / "generation" / "trajectory"

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from datasets import load_dataset

# --dataset 별 설정. task 이름이 env_name / 출력 파일명 / extract.py 의 --task 가 된다.
DATASETS = {
    "gsm8k":   dict(hf=("openai/gsm8k", "main"), splits=("train", "test")),
    # GSM8K test 1,319 문항을 8 가지로 변형한 10,552 문항 (testmini 2,400). answer 는 "4.33" 같은
    # 숫자 문자열이고 풀이는 solution 에 있다. critical thinking 유형 일부는 answer == "None"
    # (풀 수 없는 문제) 이라 생성에서 뺀다 — "####" 뒤 숫자로 채점하는 구조와 맞지 않는다.
    "gsmplus": dict(hf=("qintongli/GSM-Plus", None), splits=("test", "testmini")),
}

# src/utils.py format_prompt(template="cot") 와 한 글자도 다르지 않게.
# 끝의 "Solution:\n\n" 까지 포함 — 이 마지막 \n\n 이 논문의 "Step 1" 벡터 자리.
COT_PROMPT = (
    'You are a helpful assistant that solves problems step by step with each step '
    'signified by "Step [step_number]: ".\n'
    'Always provide your final answer after #### at the end.\n'
    '\n'
    'Question: {question}\n'
    '\n'
    'Please solve this step by step, putting each step after "Step [step_number]: " '
    'and always provide your final answer after ####.\n'
    '\n'
    'Solution:\n'
    '\n'
)


# ---------------------------------------------------------------- 답 추출 / 채점

_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _to_number(s: str):
    s = s.replace(",", "").replace("$", "").strip()
    try:
        v = float(s)
    except ValueError:
        return None
    return int(v) if v.is_integer() else v


def extract_pred(text: str):
    """'####' 뒤에서 마지막 숫자. 논문 extract_answer 의 단순화판.

    '#### 36 + 3 = 39' 처럼 수식이 오면 마지막 숫자(39)를 취한다.
    '#### $70 dollars' → 70. '####' 가 없으면 None.
    """
    if "####" not in text:
        return None
    tail = text.rsplit("####", 1)[1]
    first_line = tail.strip().split("\n", 1)[0]
    nums = _NUM.findall(first_line)
    if not nums:
        nums = _NUM.findall(tail)
    return _to_number(nums[-1]) if nums else None


def extract_gold(answer_field: str):
    """GSM8K answer 필드는 풀이 끝에 '#### 72' 형식."""
    return _to_number(answer_field.rsplit("####", 1)[1]) if "####" in answer_field else None


def grade(pred, gold) -> bool:
    if pred is None or gold is None:
        return False
    return abs(float(pred) - float(gold)) < 1e-6


# ---------------------------------------------------------------- 행 구성

def base_row(split: str, idx: int, args) -> dict:
    return {
        "env_name": f"{args.dataset}-{split}",   # extract.py 의 --level
        "env_seed": idx,                         # extract.py 의 에피소드 id (원본 데이터셋 인덱스)
        "task": args.dataset,
        "split": split,
        "prompter": "cot",              # 논문 template 이름
        "model": args.model,
        "thinking": args.thinking,
        "temperature": args.temp,
        "sampling_seed": args.sampling_seed if args.temp > 0 else None,
    }


def read_rows(path: Path) -> list:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--dataset", default="gsm8k", choices=tuple(DATASETS))
    ap.add_argument("--split", default="test", help="gsm8k: train|test, gsmplus: test|testmini")
    ap.add_argument("--limit", type=int, default=None, help="앞에서 N 문항만")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--temp", type=float, default=0.0, help="0 = greedy (논문 설정, 기존 Qwen3 궤적). 0 보다 크면 sampling")
    ap.add_argument("--sampling-seed", type=int, default=0, help="--temp > 0 일 때 재현용")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=512, help="논문 기본값")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = DATASETS[args.dataset]
    if args.split not in cfg["splits"]:
        ap.error(f"--split {args.split}: {args.dataset} 은 {cfg['splits']} 만")
    out = Path(args.out) if args.out else TRAJ_DIR / f"{args.dataset}_{args.split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(*cfg["hf"], split=args.split)
    items = list(enumerate(ds))          # 원본 인덱스를 env_seed 로 유지 (제외 문항이 있어도 안 밀림)
    if args.dataset == "gsmplus":
        n_all = len(items)
        items = [(i, it) for i, it in items if it["answer"] != "None"]
        print(f"answer == 'None' {n_all - len(items)} 문항 제외")
    if args.limit:
        items = items[:args.limit]
    print(f"{args.dataset}/{args.split}: {len(items)} 문항")

    prev = read_rows(out)
    # temperature 필드가 없는 행은 이 인자가 생기기 전의 greedy 궤적이다.
    bad = sorted({r.get("temperature", 0.0) for r in prev} - {args.temp})
    if bad:
        raise SystemExit(f"temperature 불일치: {out} 에는 {bad}, 이번 실행은 {args.temp}. --out 으로 파일을 나누세요.")
    done = {r["env_seed"] for r in prev}
    todo = [(i, it) for i, it in items if i not in done]
    print(f"이미 {len(done)}개 완료, {len(todo)}개 남음")
    if not todo:
        _summary(read_rows(out))
        return

    llm = LLM(model=args.model, tensor_parallel_size=args.tp,
              max_model_len=args.max_model_len)
    tok = AutoTokenizer.from_pretrained(args.model)
    # 기본은 greedy (--temp 0). 논문과 같고, HF 로 재현할 때 토큰 열이 맞을 가능성도 높아진다.
    sp = SamplingParams(temperature=args.temp, max_tokens=args.max_tokens,
                        seed=args.sampling_seed if args.temp > 0 else None)

    diag_shown = False
    for start in range(0, len(todo), args.chunk):
        batch = todo[start:start + args.chunk]
        prompts = [COT_PROMPT.format(question=it["question"]) for _, it in batch]
        texts = [tok.apply_chat_template([{"role": "user", "content": p}],
                                         tokenize=False, add_generation_prompt=True,
                                         enable_thinking=args.thinking)
                 for p in prompts]

        if not diag_shown:
            diag_shown = True
            print(f"template tail = {texts[0][-120:]!r}")

        outputs = llm.generate(texts, sp)

        rows = []
        for (idx, it), prompt, o in zip(batch, prompts, outputs):
            gen = o.outputs[0]
            text = gen.text            # .strip() 하지 않는다 — token_ids 가 정본
            pred = extract_pred(text)
            if args.dataset == "gsmplus":
                gold = _to_number(it["answer"])
                extra = {"gold_answer_field": it["solution"],       # "#### 4.33" 로 끝나는 풀이
                         "perturbation_type": it["perturbation_type"],
                         "seed_question": it["seed_question"]}
            else:
                gold = extract_gold(it["answer"])
                extra = {"gold_answer_field": it["answer"]}
            rows.append({**base_row(args.split, idx, args),
                         "skipped": None, "skip_detail": None,
                         "prompt": prompt,
                         "question": it["question"],
                         **extra,
                         "all_llm_output": text,
                         "parsed_llm_output": pred,
                         "eval_result": {"success": grade(pred, gold),
                                         "pred": pred, "gold": gold},
                         "eval_error": None,
                         "truncated": gen.finish_reason == "length",
                         "prompt_token_ids": list(o.prompt_token_ids),
                         "output_token_ids": list(gen.token_ids)})

        with out.open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[{start + len(batch)}/{len(todo)}] appended -> {out}")

    _summary(read_rows(out))


def _summary(rows):
    n = len(rows)
    if not n:
        return
    ok = sum(1 for r in rows if (r.get("eval_result") or {}).get("success"))
    trunc = sum(1 for r in rows if r.get("truncated"))
    no_hash = sum(1 for r in rows if "####" not in (r.get("all_llm_output") or ""))
    n_steps = Counter(len(re.findall(r"(?m)^\s*Step\s*\d+\s*:", r.get("all_llm_output") or ""))
                      for r in rows)
    print(f"\n{n} 문항 | 정답 {ok / n:.1%} | truncated {trunc} | #### 없음 {no_hash}")
    print(f"step 수 분포: {dict(sorted(n_steps.items()))}")


if __name__ == "__main__":
    main()