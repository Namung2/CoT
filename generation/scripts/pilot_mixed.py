"""K 샘플 파일럿 분석 — 같은 에피소드에서 성공과 실패가 둘 다 나오는 비율.

cot_paln.py / cot_decompose.py 를 --n-samples K 로 돌린 jsonl 들을 읽어서
(task, temperature, level) 별로 아래를 보여 준다. K 와 temperature 를 고르기 위한 표다.

샘플 분류 (inference/extract.py 가 실제로 쓰는 기준에 맞춤):
  success     라벨 == 1, 잘림/eval_error 없음       (라벨: decompose->PR, plan->CR)
  clean_fail  라벨 == 0, 잘림/eval_error 없고 파싱도 됨  <- 쓸 수 있는 실패
  junk        truncated / eval_error / unparsed      <- 추론 실패가 아니라 형식이 깨진 것

에피소드가 "mixed" = success 1개 이상 + clean_fail 1개 이상.
junk 만으로 채워진 실패는 mixed 로 치지 않는다 — temperature 를 올려서 늘어난 실패가
진짜 오답인지 깨진 출력인지 여기서 갈린다.

K 는 한 번만 크게(예: 16) 뽑으면 된다. 더 작은 K 에서의 값은 뽑아 둔 샘플에서
k 개를 비복원 추출했을 때의 기댓값으로 정확히 계산한다 (--ks).
  mixed%      k 개만 뽑았을 때 mixed 인 에피소드 비율
  pairs/ep    에피소드당 만들 수 있는 (성공, 실패) 쌍 수 = E[min(#success, #clean_fail)]
  pairs/1k    생성 샘플 1000개당 쌍 수 — GPU 비용 대비 효율. 이게 꺾이는 지점이 적정 K

    python generation/scripts/pilot_mixed.py out/cheoljin/pilot_mixed/*.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

LABEL_PRIORITY = ("PR", "success", "CR")   # inference/extract.py 와 동일


def classify(r: dict) -> str:
    """샘플 한 줄 -> success / clean_fail / truncated / eval_error / unparsed / no_label."""
    if r.get("truncated"):
        return "truncated"
    if r.get("eval_error") is not None:
        return "eval_error"
    ev = r.get("eval_result") or {}
    for key in LABEL_PRIORITY:
        if key in ev:
            ok = bool(ev[key]) if key == "success" else ev[key] == 1
            if ok:
                return "success"
            # 빈 문자열/None 만 파싱 실패. 숫자 0 은 유효한 답이다 (GSM).
            return "unparsed" if r.get("parsed_llm_output") in (None, "") else "clean_fail"
    return "no_label"


def load(paths: list) -> dict:
    """(task, temperature, level) -> {env_seed -> {sample_idx -> 분류}}.
    같은 (에피소드, sample_idx) 가 중복이면 뒤의 줄이 이긴다 (재시작으로 다시 뽑힌 경우)."""
    groups = defaultdict(lambda: defaultdict(dict))
    for path in paths:
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("skipped"):
                    continue
                key = (r.get("task"), r.get("temperature"), r["env_name"])
                eps = groups[key][r["env_seed"]]
                eps[r.get("sample_idx", len(eps))] = classify(r)
    return groups


def subsample_stats(s: int, f: int, n: int, k: int) -> tuple:
    """n 개 중 success s, clean_fail f (나머지 junk) 인 에피소드에서 k 개를 비복원 추출할 때
    (P[mixed], E[min(#success, #clean_fail)])."""
    if k > n:
        return float("nan"), float("nan")
    j, total = n - s - f, comb(n, k)
    p_mixed = e_pairs = 0.0
    for a in range(min(s, k) + 1):
        for b in range(min(f, k - a) + 1):
            if k - a - b > j:
                continue
            p = comb(s, a) * comb(f, b) * comb(j, k - a - b) / total
            if a and b:
                p_mixed += p
            e_pairs += p * min(a, b)
    return p_mixed, e_pairs


def p_bucket(p: float) -> str:
    if p == 0:
        return "0"
    if p == 1:
        return "1"
    return "(0,.25]" if p <= .25 else "(.25,.5]" if p <= .5 else "(.5,.75]" if p <= .75 else "(.75,1)"


BUCKETS = ("0", "(0,.25]", "(.25,.5]", "(.5,.75]", "(.75,1)", "1")


def analyse(eps: dict, ks: list) -> dict:
    """한 (task, temp, level) 의 에피소드들 -> 요약 dict."""
    cats, hist, per_ep = Counter(), Counter(), []
    for samples in eps.values():
        c = Counter(samples.values())
        cats.update(c)
        n, s, f = len(samples), c["success"], c["clean_fail"]
        per_ep.append((s, f, n))
        hist[p_bucket(s / n)] += 1
    n_ep, n_samp = len(per_ep), sum(cats.values())
    fails = n_samp - cats["success"]
    by_k = {}
    for k in ks:
        st = [subsample_stats(s, f, n, k) for s, f, n in per_ep if n >= k]
        if not st:
            continue
        mixed = sum(m for m, _ in st) / len(st)
        pairs = sum(p for _, p in st) / len(st)
        by_k[k] = {"mixed": mixed, "pairs_per_ep": pairs, "pairs_per_1k": 1000 * pairs / k}
    return {
        "episodes": n_ep,
        "samples": n_samp,
        "k_observed": max(n for _, _, n in per_ep),
        "success_rate": cats["success"] / n_samp,
        # 실패 중 쓸 수 있는(형식이 멀쩡한) 실패의 비율 — 낮으면 temperature 가 너무 높다
        "clean_share_of_fail": cats["clean_fail"] / fails if fails else float("nan"),
        "junk": {c: cats[c] / n_samp for c in ("truncated", "eval_error", "unparsed", "no_label")
                 if cats[c]},
        "p_hist": {b: hist[b] / n_ep for b in BUCKETS},
        "by_k": by_k,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="K 샘플 jsonl 파일들")
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 4, 8, 12, 16, 24, 32],
                    help="이 K 들에서의 mixed 비율을 계산 (뽑아 둔 K 이하만)")
    ap.add_argument("--json", default=None, help="요약을 이 경로에 json 으로도 저장")
    args = ap.parse_args()

    groups = load(args.paths)
    if not groups:
        raise SystemExit("읽을 샘플이 없음")

    result = {}
    for (task, temp, level) in sorted(groups, key=lambda k: (str(k[0]), k[1] or 0, k[2])):
        a = analyse(groups[(task, temp, level)], args.ks)
        result[f"{task}|t{temp}|{level}"] = a
        print(f"\n== {task}  temp={temp}  {level}")
        print(f"   {a['episodes']} eps x K={a['k_observed']} | success {a['success_rate']:.1%} | "
              f"실패 중 clean {a['clean_share_of_fail']:.1%} | junk "
              + (", ".join(f"{c} {v:.1%}" for c, v in a["junk"].items()) or "없음"))
        print("   에피소드별 성공률 p 분포: "
              + "  ".join(f"{b}:{a['p_hist'][b]:.0%}" for b in BUCKETS))
        print(f"   {'K':>4} {'mixed%':>8} {'pairs/ep':>9} {'pairs/1k':>9}")
        for k, v in a["by_k"].items():
            print(f"   {k:>4} {v['mixed']:>8.1%} {v['pairs_per_ep']:>9.2f} {v['pairs_per_1k']:>9.1f}")

    # task x temp 로 레벨을 합친 한 줄 요약 (에피소드 수 가중)
    print("\n== 레벨 합산 (task x temperature)")
    pooled = defaultdict(dict)
    for (task, temp, level), eps in groups.items():
        pooled[(task, temp)].update({(level, sd): s for sd, s in eps.items()})
    for (task, temp) in sorted(pooled, key=lambda k: (str(k[0]), k[1] or 0)):
        a = analyse(pooled[(task, temp)], args.ks)
        result[f"{task}|t{temp}|ALL"] = a
        ks = "  ".join(f"K{k}:{v['mixed']:.0%}/{v['pairs_per_1k']:.0f}" for k, v in a["by_k"].items())
        print(f"   {task:<10} temp={temp}  success {a['success_rate']:.1%}  "
              f"실패 중 clean {a['clean_share_of_fail']:.1%}  | mixed%/pairs per 1k -> {ks}")

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        print(f"\nsaved -> {args.json}")


if __name__ == "__main__":
    main()
