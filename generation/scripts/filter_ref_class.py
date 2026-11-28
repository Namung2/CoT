"""ref 파일에서 분류가 --keep 인 줄만 골라 새 ref 파일을 쓴다 (분류 기준은 pilot_mixed.classify).

쌍 수집을 한쪽 방향만 채울 때 쓴다. 예: ref 가 실패인 문항만 다시 뽑아 실패 -> 성공 쌍을 만든다.

    python generation/scripts/filter_ref_class.py --ref <ref.jsonl> --out <out.jsonl> --keep clean_fail
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

from pilot_mixed import classify


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", nargs="+", default=["clean_fail"])
    ap.add_argument("--seed-start", type=int, default=0, help="이 env_seed 부터")
    args = ap.parse_args()

    counts = Counter()
    with open(args.ref, encoding="utf-8") as f, open(args.out, "w", encoding="utf-8") as o:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("skipped") or r["env_seed"] < args.seed_start:
                continue
            cls = classify(r)
            counts[cls] += 1
            if cls in args.keep:
                o.write(line)
    print(f"[filter] {args.ref}: {dict(counts)} -> keep {args.keep} = "
          f"{sum(counts[k] for k in args.keep)} -> {args.out}")


if __name__ == "__main__":
    main()
