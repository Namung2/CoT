"""같은 에피소드의 (성공, 실패) 쌍 수집 — 기존 단일 샘플 데이터 기준, 조기 종료.

이미 뽑아 둔 데이터(plan_no_thinking.jsonl / decompose_no_thinking.jsonl)의 샘플을
에피소드의 첫 번째 샘플(ref)로 쓰고, 같은 프롬프트를 다시 샘플링해서 반대 결과가
나오면 그 에피소드는 즉시 끝낸다. 에피소드당 필요한 것은 성공 1개 + 실패 1개뿐이다.

  ref 가 성공  -> 실패가 나올 때까지 뽑는다
  ref 가 실패  -> 성공이 나올 때까지 뽑는다
  최대 --max-draws 번 뽑고도 안 나오면 그 에피소드는 포기 (쌍 없음)

깨진 출력(truncated / eval_error / unparsed)은 쓸 수 없으므로:
  - ref 가 깨진 출력이면 그 에피소드는 통째로 건너뛴다 (ref_junk 줄만 남김)
  - 새로 뽑은 샘플이 깨진 출력이면 실패로 치지 않고 버린 뒤 계속 뽑는다
    (횟수는 소모한다 — max-draws 는 생성 횟수 상한)
분류 기준은 classify.classify 와 같다 (라벨: decompose->PR, plan->CR, gsm->success).

GSM8K / GSM-Plus (--task gsm8k|gsmplus) 도 같은 방식이다. ref 는 gsm_gen/gen.py 가 greedy
(temperature 0) 로 뽑은 한 개이고, 새 샘플은 --temp 로 샘플링한다. "####" 가 없거나
max_tokens 에서 잘린 출력이 깨진 출력이다. 채점은 gsm_gen/gen.py 의 extract_pred / grade 를
그대로 쓰고 정답은 ref 줄의 eval_result.gold 에서 가져온다. output_token_ids 도 저장한다.

파일럿용 옵션:
  --no-early-stop  쌍이 나와도 멈추지 않고 모든 에피소드를 max-draws 번 뽑는다. 이렇게 뽑아 두면
                   pair_stats.py 가 "최대 K 번일 때 쌍 비율 / 평균 뽑기 수"를 K 별로 계산한다.
  --sample N       범위 안의 ref 에서 N 개를 무작위로 고른다 (GSM-Plus 는 같은 원문제의 변형이
                   연달아 있어서 앞에서부터 자르면 치우친다).

프롬프트는 다시 만들지 않고 ref 줄에 저장된 것을 그대로 쓴다 — 글자 단위로 동일함이
보장되고 OmniBot 을 다시 돌릴 필요가 없다. plan 의 optimal_action_seq 도 ref 에서 가져온다.

생성은 라운드 방식이다. 라운드 d 에서 아직 안 끝난 에피소드마다 1개씩 뽑아 채점하고,
끝난 에피소드를 뺀 나머지만 라운드 d+1 로 넘긴다. 샘플링 시드는 sampling_seed + d
(d>=1) — ref 는 시드 0 으로 뽑혔으므로 같은 시드를 피해야 같은 출력이 다시 나오지 않는다.

출력 jsonl (줄 하나 = 샘플 하나, 라운드마다 append):
  sample_idx 0   = ref 샘플 복사 (from_ref=True) — 파일만으로 쌍을 만들 수 있게
  sample_idx d   = d 번째로 새로 뽑은 샘플
  sample_class   = success / clean_fail / truncated / eval_error / unparsed
  ref_class      = 이 에피소드 ref 의 분류
  is_pair        = 이 샘플이 ref 의 반대 결과인가 (에피소드당 최대 1개, 그 뒤로는 안 뽑음)
중간에 죽어도 같은 명령으로 다시 실행하면 에피소드별로 뽑던 횟수부터 이어서 간다.

    python generation/scripts/gen_pair.py --task plan --episodes 900
    python generation/scripts/gen_pair.py --task decompose --episodes 2900 --max-draws 8
    python generation/scripts/gen_pair.py --task gsmplus --sample 300 --max-draws 16 --no-early-stop
"""
from __future__ import annotations

import argparse
import json
import random
import re
import signal
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

from classify import classify

BABYAI, GSM = ("plan", "decompose"), ("gsm8k", "gsmplus")
ROOT = Path(__file__).resolve().parents[2]
REF_DIR = Path("/dataset/cot/generation/trajectory")   # 읽기만 한다
REF_FILE = {"plan": "plan_no_thinking.jsonl", "decompose": "decompose_no_thinking.jsonl",
            "gsm8k": "gsm8k_test.jsonl", "gsmplus": "gsmplus_test.jsonl"}
OPPOSITE = {"success": "clean_fail", "clean_fail": "success"}
# 생성 결과로 덮어쓰는 필드 (나머지는 ref 줄에서 그대로 가져온다)
GEN_KEYS = ("all_llm_output", "parsed_llm_output", "eval_result", "eval_error", "truncated",
            "output_token_ids")


# ── GSM 채점: gsm_gen/gen.py 의 extract_pred / grade 와 같은 규칙 ──────────────
# (그 파일은 맨 위에서 datasets 를 import 하는데 cot_llm 환경에 없어서 import 하지 않고 옮겨 왔다.
#  규칙을 바꾸면 ref 와 채점이 달라지므로 두 곳을 같이 바꿀 것.)
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _to_number(s: str):
    s = s.replace(",", "").replace("$", "").strip()
    try:
        v = float(s)
    except ValueError:
        return None
    return int(v) if v.is_integer() else v


def gsm_extract_pred(text: str):
    """'####' 뒤 첫 줄의 마지막 숫자. '####' 가 없으면 None."""
    if "####" not in text:
        return None
    tail = text.rsplit("####", 1)[1]
    nums = _NUM.findall(tail.strip().split("\n", 1)[0]) or _NUM.findall(tail)
    return _to_number(nums[-1]) if nums else None


def gsm_grade(pred, gold) -> bool:
    if pred is None or gold is None:
        return False
    return abs(float(pred) - float(gold)) < 1e-6


def evaluate(task: str, evaluator, ref: dict, text: str, eval_timeout: int):
    """생성 텍스트 -> (parsed, eval_result, eval_error). 채점 방식은 원 스크립트와 동일."""
    level, seed = ref["env_name"], ref["env_seed"]
    if task in GSM:
        pred, gold = gsm_extract_pred(text), ref["eval_result"]["gold"]
        return pred, {"success": gsm_grade(pred, gold), "pred": pred, "gold": gold}, None

    from decompose_gen import gen as D          # vendor 경로 추가 + 파서/타임아웃 재사용
    from runner.env_loader import make_env
    if task == "plan":
        from llms.utils import parser as plan_parser
        pred = plan_parser(text, "plan")       # "" 이면 마커 미출력 = 파싱 실패 (CR=0 으로 나옴)
        try:
            return pred, evaluator.evaluate(level, seed,
                                            optimal_action_seq=ref["optimal_action_seq"],
                                            llm_action_seq=pred), None
        except Exception as e:
            return pred, None, f"{type(e).__name__}: {e}"

    pred = D.parse_decompose_output(text)
    env = None
    try:
        env = make_env(level, seed)             # evaluator 가 살아있는 env 를 받는다
        old = signal.signal(signal.SIGALRM, D._eval_timeout_handler)
        signal.alarm(eval_timeout)
        try:
            ev = evaluator.evaluate(env, pred)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
        return pred, ev, None
    except Exception as e:                      # 파싱 실패, 봇 실행 예외, eval 타임아웃
        return pred, None, f"{type(e).__name__}: {e}"
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass


def load_refs(path: Path, level: str | None, start: int, episodes: int | None) -> list:
    """ref 파일에서 env_seed 가 [start, start+episodes) 인 줄 (skip 줄 제외). episodes=None 이면 끝까지."""
    refs = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("skipped") or (level and r["env_name"] != level):
                continue
            if r["env_seed"] >= start and (episodes is None or r["env_seed"] < start + episodes):
                refs.append(r)
    return refs


def load_state(path: Path, args) -> dict:
    """이전 run 의 줄들 -> {(env_name, env_seed): {"draws": 뽑은 횟수, "done": 끝났는가}}.
    설정이 다른 run 이 한 파일에 섞이면 안 되므로 temperature 가 다르면 중단한다."""
    state = {}
    if not path.exists():
        return state
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:    # 하드 킬로 잘린 마지막 줄
                continue
            if r.get("temperature") not in (None, args.temp) and not r.get("from_ref"):
                sys.exit(f"temperature 불일치: 파일에는 {r['temperature']}, 이번 실행은 "
                         f"{args.temp}. --out 을 다른 파일로 지정할 것")
            st = state.setdefault((r["env_name"], r["env_seed"]),
                                  {"draws": 0, "done": False, "pair": False})
            st["pair"] = st["pair"] or bool(r.get("is_pair"))
            st["draws"] = max(st["draws"], r["sample_idx"])
            if r.get("ref_junk") or (r.get("is_pair") and not args.no_early_stop):
                st["done"] = True
    return state


def append(path: Path, rows: list):
    if rows:
        with path.open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=list(BABYAI + GSM))
    ap.add_argument("--ref", default=None,
                    help="기존 단일 샘플 jsonl (기본: /dataset/cot/generation/trajectory/ 아래 "
                         "{task}_no_thinking.jsonl, gsm8k_test.jsonl, gsmplus_test.jsonl)")
    ap.add_argument("--level", default=None, help="ref 에 레벨이 여럿이면 하나만 고른다")
    ap.add_argument("--seed-start", type=int, default=0, help="이 env_seed 부터")
    ap.add_argument("--episodes", type=int, default=None,
                    help="env_seed 범위 크기 (기본: ref 끝까지)")
    ap.add_argument("--sample", type=int, default=None,
                    help="범위 안의 ref 에서 이 개수만 무작위로 고른다 (파일럿용)")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--no-early-stop", action="store_true",
                    help="쌍이 나와도 멈추지 않고 max-draws 번 다 뽑는다 (파일럿용)")
    ap.add_argument("--max-draws", type=int, default=8, help="에피소드당 새로 뽑는 횟수 상한")
    ap.add_argument("--chunk", type=int, default=1024,
                    help="한 번에 라운드를 돌릴 에피소드 수 (크면 뒤 라운드에서도 배치가 덜 빈다)")
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="기본: plan/decompose 8192, gsm 512 (ref 를 뽑을 때와 같은 값)")
    ap.add_argument("--max-model-len", type=int, default=None,
                    help="기본: plan/decompose 16384, gsm 4096")
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel size")
    ap.add_argument("--sampling-seed", type=int, default=0,
                    help="라운드 d 의 시드는 sampling_seed + d (ref 는 시드 0 으로 뽑힘)")
    ap.add_argument("--eval-timeout", type=int, default=10, help="decompose 채점 1건당 제한(초)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    gsm = args.task in GSM
    args.max_tokens = args.max_tokens or (512 if gsm else 8192)
    args.max_model_len = args.max_model_len or (4096 if gsm else 16384)
    ref_path = Path(args.ref) if args.ref else REF_DIR / REF_FILE[args.task]
    out = Path(args.out) if args.out else \
        ROOT / "generation" / "trajectory" / f"{args.task}_pair_t{args.temp:g}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    refs = load_refs(ref_path, args.level, args.seed_start, args.episodes)
    if not refs:
        sys.exit(f"{ref_path} 에 해당 범위의 에피소드가 없음")
    if args.sample and args.sample < len(refs):
        refs = sorted(random.Random(args.sample_seed).sample(refs, args.sample),
                      key=lambda r: r["env_seed"])
    state = load_state(out, args)
    evaluator = None
    if not gsm:
        from decompose_gen import gen as _decompose_gen  # noqa: F401 — llm-babybench vendor 경로를 sys.path 에 넣는다
        from evaluators import get_evaluator
        evaluator = get_evaluator(args.task)

    # ── ref 샘플 기록: 깨진 출력이면 그 에피소드는 여기서 끝 ─────────────────
    rows, todo = [], []
    for ref in refs:
        key = (ref["env_name"], ref["env_seed"])
        cls = classify(ref)
        if key not in state:
            rows.append({**ref, "sample_idx": 0, "from_ref": True, "ref_class": cls,
                         "sample_class": cls, "is_pair": False,
                         "ref_junk": cls not in OPPOSITE})
            state[key] = {"draws": 0, "done": cls not in OPPOSITE, "pair": False}
        if not state[key]["done"] and state[key]["draws"] < args.max_draws:
            todo.append((ref, cls))
    append(out, rows)
    n_junk = sum(classify(r) not in OPPOSITE for r in refs)
    print(f"[{args.task}] ref {len(refs)} eps (seed {args.seed_start}~) | "
          f"ref 깨진 출력 {n_junk} 건너뜀 | 뽑을 에피소드 {len(todo)}")

    if todo:
        llm = LLM(model=args.model, tensor_parallel_size=args.tp,
                  max_model_len=args.max_model_len)
        tok = AutoTokenizer.from_pretrained(args.model)

    for c0 in range(0, len(todo), args.chunk):
        chunk = todo[c0:c0 + args.chunk]
        texts = {ref["env_seed"]: tok.apply_chat_template(
                     [{"role": "user", "content": ref["prompt"]}], tokenize=False,
                     add_generation_prompt=True, enable_thinking=bool(ref.get("thinking")))
                 for ref, _ in chunk}
        if c0 == 0:
            print(f"template tail = {next(iter(texts.values()))[-120:]!r}")

        for d in range(1, args.max_draws + 1):
            # 이 라운드에 뽑을 에피소드: 안 끝났고, (재시작 시) 이미 d 번째를 뽑지 않은 것
            active = [(ref, cls) for ref, cls in chunk
                      if not state[(ref["env_name"], ref["env_seed"])]["done"]
                      and state[(ref["env_name"], ref["env_seed"])]["draws"] < d]
            if not active:
                continue
            sp = SamplingParams(temperature=args.temp, max_tokens=args.max_tokens,
                                seed=args.sampling_seed + d)
            outputs = llm.generate([texts[ref["env_seed"]] for ref, _ in active], sp)

            rows, found = [], 0
            for (ref, ref_cls), o in zip(active, outputs):
                c = o.outputs[0]
                # GSM 은 token_ids 가 정본이라 ref 와 똑같이 strip 하지 않는다
                text = c.text if gsm else c.text.strip()
                pred, ev, err = evaluate(args.task, evaluator, ref, text, args.eval_timeout)
                row = {**{k: ref[k] for k in ref if k not in GEN_KEYS},
                       "all_llm_output": text, "parsed_llm_output": pred,
                       "eval_result": ev, "eval_error": err,
                       "truncated": c.finish_reason == "length",
                       **({"output_token_ids": list(c.token_ids)} if gsm else {}),
                       "temperature": args.temp, "sampling_seed": args.sampling_seed + d,
                       "sample_idx": d, "from_ref": False, "ref_class": ref_cls,
                       "ref_junk": False}
                row["sample_class"] = classify(row)
                # 깨진 출력은 실패로 치지 않는다 — 반대 결과는 success / clean_fail 뿐
                row["is_pair"] = row["sample_class"] == OPPOSITE[ref_cls]
                rows.append(row)
                st = state[(ref["env_name"], ref["env_seed"])]
                st["draws"] = d
                if row["is_pair"]:
                    found += 1
                    st["pair"] = True
                    if not args.no_early_stop:
                        st["done"] = True
            append(out, rows)
            print(f"[{args.task}] eps {c0}~{c0 + len(chunk) - 1} round {d}/{args.max_draws}: "
                  f"뽑음 {len(active)}  쌍 완성 {found}  -> {out}", flush=True)

    # ── 요약 (이번 범위 기준) ────────────────────────────────────────────────
    by_ref, draws = Counter(), 0
    for ref in refs:
        st = state[(ref["env_name"], ref["env_seed"])]
        cls = classify(ref)
        draws += st["draws"]
        by_ref[(cls if cls in OPPOSITE else "junk",
                "pair" if st["pair"] and cls in OPPOSITE else "no_pair")] += 1
    pairs = by_ref[("success", "pair")] + by_ref[("clean_fail", "pair")]
    usable = len(refs) - n_junk
    print(f"\n[{args.task}] {len(refs)} eps | ref 깨진 출력 {n_junk} | "
          f"쌍 {pairs}/{usable} ({pairs / max(usable, 1):.1%})")
    print(f"   ref 성공 -> 실패 찾음 {by_ref[('success', 'pair')]} / 못 찾음 {by_ref[('success', 'no_pair')]}")
    print(f"   ref 실패 -> 성공 찾음 {by_ref[('clean_fail', 'pair')]} / 못 찾음 {by_ref[('clean_fail', 'no_pair')]}")
    print(f"   새로 뽑은 샘플 {draws} (에피소드당 {draws / max(usable, 1):.2f}, "
          f"1000개당 쌍 {1000 * pairs / max(draws, 1):.0f})")


if __name__ == "__main__":
    main()
