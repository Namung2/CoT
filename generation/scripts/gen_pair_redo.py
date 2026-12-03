"""깨진 출력 때문에 쌍을 못 만든 문항만 다시 뽑는다. 입력은 pair_check/redo_list.py 가 만든 목록 하나뿐이다.

gen_pair.py (팀원 것, 건드리지 않는다) 와 같은 것
    프롬프트 (목록에 저장된 문자열 그대로), chat template, 채점 (gen_pair.evaluate), 분류 (classify.classify),
    라운드 방식 (라운드마다 아직 안 끝난 문항에서 1개씩), 출력 줄의 필드.
다른 것
    - 깨진 출력은 횟수를 소모하지 않는다. 문항마다 "멀쩡한 샘플 need 개" 를 채울 때까지 뽑는다 (또는 쌍이 나오면 끝).
      끝없이 도는 것을 막으려고 문항당 라운드 수를 --max-rounds 로 막는다.
    - redo_kind = "ref" 문항은 ref 가 없다. 처음 나온 멀쩡한 샘플을 새 ref 로 삼고 (sample_idx 0, from_ref True, new_ref True),
      그 뒤 need 번 안에 반대 결과를 찾는다. 원래 ref 는 BabyAI 가 sampling seed 0, GSM 이 greedy 였지만 새 ref 는 --temp 로 샘플링한 것이다.
    - redo_kind = "draws" 문항은 목록의 ref_class 를 그대로 쓰고 need (= 지운 깨진 샘플 수) 번 더 뽑는다.
    - sampling seed 는 --sampling-seed + 라운드 번호. 기본 1000 이라 gen_pair.py 가 쓴 seed (1 … max-draws) 와 겹치지 않는다.
    - sample_idx 는 목록의 next_idx 부터 이어 붙인다 (기존 파일의 번호와 겹치지 않는다).

출력 jsonl (줄 하나 = 샘플 하나, 라운드마다 append. 깨진 출력도 적는다 — 이어 돌리기와 집계에 필요. 나중에 pair_check/redo_list.py --drop-junk 로 지운다)
    gen_pair.py 의 필드 + redo (True), redo_kind, redo_round, new_ref (새 ref 인 줄만 True)
중간에 죽어도 같은 명령으로 다시 실행하면 문항별로 돌던 라운드부터 이어서 간다.

    python generation/scripts/gen_pair_redo.py --list generation/trajectory/llama3.1-8b/redo/plan_redo_list.jsonl --temp 0.7 --dry-run
    python generation/scripts/gen_pair_redo.py --list generation/trajectory/llama3.1-8b/redo/plan_redo_list.jsonl --temp 0.7
    python generation/scripts/gen_pair_redo.py --list generation/trajectory/llama3.1-8b/redo/gsm8k_redo_list.jsonl --temp 1.0 --max-tokens 1024
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classify import classify      # noqa: E402

GSM = ("gsm8k", "gsmplus")
OPPOSITE = {"success": "clean_fail", "clean_fail": "success"}
HELPER = ("redo_kind", "need", "ref_class", "old_ref_class", "next_idx", "n_junk_draws", "gold")     # 목록에만 있는 필드


def load_list(path: Path, kinds: list[str]) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [r for r in map(json.loads, filter(str.strip, f)) if r["redo_kind"] in kinds]


def init_state(items: list[dict], out: Path, temp: float) -> dict:
    """문항별 상태. 이전 실행의 출력 줄이 있으면 거기서 이어 간다."""
    state = {(r["env_name"], r["env_seed"]): dict(ref_class=r["ref_class"], need=r["need"], idx=r["next_idx"], rounds=0, done=False, pair=False)
             for r in items}
    if not out.exists():
        return state
    with out.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:            # 하드 킬로 잘린 마지막 줄
                continue
            st = state.get((r["env_name"], r["env_seed"]))
            if st is None:
                continue
            if r.get("temperature") != temp:
                sys.exit(f"temperature 불일치: 파일에는 {r.get('temperature')}, 이번 실행은 {temp}. --out 을 다른 파일로 지정할 것")
            st["rounds"] = max(st["rounds"], r["redo_round"])
            st["idx"] = max(st["idx"], r["sample_idx"] + 1)
            if r.get("new_ref"):
                st["ref_class"] = r["sample_class"]
            elif r["sample_class"] in OPPOSITE and st["ref_class"] is not None:
                st["need"] -= 1
            if r.get("is_pair"):
                st["pair"] = st["done"] = True
    for st in state.values():
        st["done"] = st["done"] or st["need"] <= 0
    return state


def summary(items: list[dict], state: dict) -> str:
    c = Counter()
    for r in items:
        st = state[(r["env_name"], r["env_seed"])]
        c[(r["redo_kind"], "pair" if st["pair"] else ("no_ref" if st["ref_class"] is None else ("no_pair" if st["done"] else "unfinished")))] += 1
    return "  ".join(f"{k}/{v}={n}" for (k, v), n in sorted(c.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", type=Path, required=True, help="pair_check/redo_list.py 가 만든 <task>_redo_list.jsonl")
    ap.add_argument("--kinds", nargs="+", default=["ref", "draws"], choices=["ref", "draws"])
    ap.add_argument("--temp", type=float, required=True, help="기존 쌍 파일과 같은 값 (BabyAI 0.7, GSM 1.0)")
    ap.add_argument("--max-rounds", type=int, default=48, help="문항당 생성 횟수 상한 (깨진 출력 포함)")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--max-tokens", type=int, default=None, help="기본: plan/decompose 8192, gsm 512 (gen_pair.py 와 같은 값). 잘림을 줄이려면 키운다")
    ap.add_argument("--max-model-len", type=int, default=None, help="기본: plan/decompose 16384, gsm 4096")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--sampling-seed", type=int, default=1000, help="라운드 d 의 seed = sampling_seed + d")
    ap.add_argument("--eval-timeout", type=int, default=10)
    ap.add_argument("--out", type=Path, default=None, help="기본: <list 폴더>/<task>_redo_t<temp>.jsonl")
    ap.add_argument("--dry-run", action="store_true", help="모델을 올리지 않고 대상 문항 수만 찍는다")
    a = ap.parse_args()

    items = load_list(a.list, a.kinds)
    if not items:
        sys.exit(f"{a.list}: 대상 문항이 없다")
    tasks = {r["task"] for r in items}
    if len(tasks) != 1:
        sys.exit(f"목록에 task 가 여럿이다: {tasks}")
    task = tasks.pop()
    gsm = task in GSM
    a.max_tokens = a.max_tokens or (512 if gsm else 8192)
    a.max_model_len = a.max_model_len or (4096 if gsm else 16384)
    out = a.out or a.list.parent / f"{task}_redo_t{a.temp:g}.jsonl"
    state = init_state(items, out, a.temp)
    todo = [r for r in items if not state[(r["env_name"], r["env_seed"])]["done"] and state[(r["env_name"], r["env_seed"])]["rounds"] < a.max_rounds]
    kinds = Counter(r["redo_kind"] for r in items)
    print(f"[{task}] 목록 {len(items)} 문항 (ref {kinds['ref']}, draws {kinds['draws']}) | 이번에 뽑을 문항 {len(todo)} | "
          f"temp {a.temp} max_tokens {a.max_tokens} max_rounds {a.max_rounds} -> {out}")
    print(f"[{task}] 지금 상태: {summary(items, state)}")
    if a.dry_run or not todo:
        return

    from vllm import LLM, SamplingParams          # 여기서부터 GPU 가 필요하다
    from transformers import AutoTokenizer
    from gen_pair import append, evaluate         # 채점은 gen_pair.py 것을 그대로 쓴다
    evaluator = None
    if not gsm:
        from decompose_gen import gen as _decompose_gen  # noqa: F401 — llm-babybench vendor 경로를 sys.path 에 넣는다
        from evaluators import get_evaluator
        evaluator = get_evaluator(task)
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_model_len)
    tok = AutoTokenizer.from_pretrained(a.model)

    for c0 in range(0, len(todo), a.chunk):
        chunk = todo[c0:c0 + a.chunk]
        texts = {(r["env_name"], r["env_seed"]): tok.apply_chat_template(
                     [{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True,
                     enable_thinking=bool(r.get("thinking"))) for r in chunk}
        if c0 == 0:
            print(f"template tail = {next(iter(texts.values()))[-120:]!r}")
        for d in range(1, a.max_rounds + 1):
            active = [r for r in chunk if not state[(r["env_name"], r["env_seed"])]["done"] and state[(r["env_name"], r["env_seed"])]["rounds"] < d]
            if not active:
                continue
            sp = SamplingParams(temperature=a.temp, max_tokens=a.max_tokens, seed=a.sampling_seed + d)
            outputs = llm.generate([texts[(r["env_name"], r["env_seed"])] for r in active], sp)
            rows, n = [], Counter()
            for item, o in zip(active, outputs):
                st, c = state[(item["env_name"], item["env_seed"])], o.outputs[0]
                text = c.text if gsm else c.text.strip()                    # GSM 은 token_ids 가 정본이라 strip 하지 않는다
                ref = {**item, "eval_result": {"gold": item["gold"]}} if gsm else item
                pred, ev, err = evaluate(task, evaluator, ref, text, a.eval_timeout)
                row = {**{k: v for k, v in item.items() if k not in HELPER},
                       "all_llm_output": text, "parsed_llm_output": pred, "eval_result": ev, "eval_error": err,
                       "truncated": c.finish_reason == "length", **({"output_token_ids": list(c.token_ids)} if gsm else {}),
                       "temperature": a.temp, "sampling_seed": a.sampling_seed + d, "ref_junk": False,
                       "redo": True, "redo_kind": item["redo_kind"], "redo_round": d, "new_ref": False}
                cls = row["sample_class"] = classify(row)
                st["rounds"] = d
                if st["ref_class"] is None and cls in OPPOSITE:              # 새 ref
                    st["ref_class"] = cls
                    row.update(sample_idx=0, from_ref=True, new_ref=True, ref_class=cls, is_pair=False)
                    n["new_ref"] += 1
                else:
                    row.update(sample_idx=st["idx"], from_ref=False, ref_class=st["ref_class"],
                               is_pair=st["ref_class"] is not None and cls == OPPOSITE.get(st["ref_class"]))
                    st["idx"] += 1
                    if cls in OPPOSITE and st["ref_class"] is not None:
                        st["need"] -= 1
                    if row["is_pair"]:
                        st["pair"] = True
                        n["pair"] += 1
                    st["done"] = row["is_pair"] or st["need"] <= 0
                n["junk"] += cls not in OPPOSITE
                rows.append(row)
            append(out, rows)
            print(f"[{task}] 문항 {c0}~{c0 + len(chunk) - 1} round {d}/{a.max_rounds}: 뽑음 {len(active)}  새 ref {n['new_ref']}  "
                  f"쌍 완성 {n['pair']}  깨진 출력 {n['junk']}", flush=True)

    print(f"\n[{task}] 끝: {summary(items, state)}")


if __name__ == "__main__":
    main()
