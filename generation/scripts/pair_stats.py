"""cot_pair.py 출력 분석 — "최대 K 번 뽑을 때" 쌍 비율과 생성량을 K 별로 계산.

에피소드마다 ref(sample_idx 0) 의 반대 결과가 처음 나온 뽑기 번호만 알면 된다:
  쌍 비율(K)   = 처음 나온 번호 <= K 인 에피소드 비율   (ref 가 깨진 출력인 에피소드는 분모에서 제외)
  평균 뽑기(K) = min(처음 나온 번호, K) 의 평균          (조기 종료했을 때 실제로 뽑게 되는 수)
  쌍/1k        = 생성 샘플 1000개당 쌍 수 — GPU 비용 대비 효율

조기 종료로 뽑은 파일이든 --no-early-stop 파일럿이든 같은 계산이 맞다 (K 는 파일의 max-draws 이하만).
깨진 출력(truncated / eval_error / unparsed)은 cot_pair.py 가 이미 쌍에서 뺐다 (is_pair=False).

    python generation/scripts/pair_stats.py out/cheoljin/gsm_pilot/*.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

JUNK = ("truncated", "eval_error", "unparsed", "no_label")


def load(path: Path) -> dict:
    """env_seed -> {"ref": 분류, "first": 반대 결과가 처음 나온 번호|None, "draws": 뽑은 수, "junk": 깨진 새 샘플 수}."""
    eps = defaultdict(lambda: {"ref": None, "first": None, "draws": 0, "junk": 0})
    meta = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            e = eps[r["env_seed"]]
            if r["from_ref"]:
                e["ref"] = r["sample_class"]
                continue
            meta = {"task": r.get("task"), "temp": r.get("temperature"), "level": r["env_name"]}
            e["draws"] = max(e["draws"], r["sample_idx"])
            e["junk"] += r["sample_class"] in JUNK
            if r["is_pair"] and (e["first"] is None or r["sample_idx"] < e["first"]):
                e["first"] = r["sample_idx"]
    return eps, meta


def table(eps: list, ks: list) -> list:
    rows = []
    for k in ks:
        ok = [e for e in eps if e["draws"] >= k or (e["first"] is not None and e["first"] <= k)]
        if len(ok) < len(eps) or not ok:      # 이 K 까지 뽑지 않은 에피소드가 있으면 계산 불가
            continue
        pairs = sum(e["first"] is not None and e["first"] <= k for e in ok)
        draws = sum(min(e["first"] or k, k) for e in ok)
        rows.append((k, pairs, pairs / len(ok), draws / len(ok), 1000 * pairs / draws))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16])
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    result = {}
    for path in sorted(args.paths):
        eps, meta = load(Path(path))
        if not meta:
            continue
        ref = Counter(e["ref"] for e in eps.values())
        usable = {c: [e for e in eps.values() if e["ref"] == c] for c in ("success", "clean_fail")}
        both = usable["success"] + usable["clean_fail"]
        n_new = sum(e["draws"] for e in both)
        n_junk = sum(e["junk"] for e in both)
        print(f"\n== {meta['task']}  temp={meta['temp']}  {meta['level']}  ({Path(path).name})")
        print(f"   ref {len(eps)} eps: 성공 {ref['success']}  실패 {ref['clean_fail']}  "
              f"깨진 출력 {len(eps) - len(both)} (제외) | 새 샘플 {n_new} 중 깨진 출력 "
              f"{n_junk} ({n_junk / max(n_new, 1):.1%})")
        out = {"ref": dict(ref), "new_samples": n_new, "new_junk": n_junk, "by_k": {}}
        print(f"   {'K':>3} {'쌍':>6} {'쌍%':>7} {'평균뽑기':>8} {'쌍/1k':>7}   "
              f"{'ref성공→실패':>14} {'ref실패→성공':>14}")
        for k, pairs, rate, mean, per1k in table(both, args.ks):
            sub = {}
            for c in ("success", "clean_fail"):
                t = table(usable[c], [k]) if usable[c] else []
                sub[c] = f"{t[0][1]}/{len(usable[c])} ({t[0][2]:.0%})" if t else "-"
            print(f"   {k:>3} {pairs:>6} {rate:>7.1%} {mean:>8.2f} {per1k:>7.0f}   "
                  f"{sub['success']:>14} {sub['clean_fail']:>14}")
            out["by_k"][k] = {"pairs": pairs, "pair_rate": rate, "mean_draws": mean,
                              "pairs_per_1k": per1k}
        result[Path(path).name] = {**meta, **out}

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        print(f"\nsaved -> {args.json}")


if __name__ == "__main__":
    main()
