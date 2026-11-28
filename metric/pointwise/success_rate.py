#!/usr/bin/env python
"""status probe 의 P(success) 를 네 데이터셋 2×2 로 그린다 (predict/plot.py success_rate 패널의 묶음본).

입력: predict/probing.py --label status, --pct 없는 마지막 토큰 run 의 test_pred.parquet 네 개 (기본 RUNS).
      값·오차막대 계산과 패널 모양은 predict/plot.py 의 metric_success_rate / _success_rate_axes 를 그대로 import 해서 쓴다
      (에피소드 × step 의 p 는 seed 평균, 성공/실패 × step 평균, 오차막대 95% CI, 0.5 기준선).

출력 (metric/pointwise/figures/): success_rate_all.png, success_rate_all.csv (dataset, group, step, p_mean, ci95, n)

Usage:
    python metric/pointwise/success_rate.py
    python metric/pointwise/success_rate.py --run gsm8k=predict/output/gsm8k_status_last_token
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "predict"))
from common import ROOT, OUT, DATASET_NAME                       # noqa: E402
from plot import metric_success_rate, _success_rate_axes          # noqa: E402

RUNS = {"plan": "plan_status_notitle_last_token", "decompose": "decompose_status_notitle_last_token",
        "gsm8k": "gsm8k_status_last_token", "gsmplus": "gsmplus_status_last_token"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs="+", default=None, metavar="NAME=RUN", help="기본 RUNS 를 덮어쓸 run (dataset=경로)")
    ap.add_argument("--out", type=Path, default=OUT / "success_rate_all.png")
    a = ap.parse_args()
    runs = {d: ROOT / "predict" / "output" / r for d, r in RUNS.items()}
    for c in a.run or ():
        d, r = c.split("=", 1)
        runs[d] = Path(r)
    curves = [(d, metric_success_rate(r, d)) for d, r in runs.items()]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.6), sharey=True)
    for k, (ax, (d, sr)) in enumerate(zip(axes.flat, curves)):
        _success_rate_axes(ax, sr, DATASET_NAME.get(d, d), k % 2 == 0)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=200)
    plt.close(fig)
    pd.concat([c for _, c in curves]).to_csv(a.out.with_suffix(".csv"), index=False)
    for d, sr in curves:
        print(d, sr.pivot_table(index="step", columns="group", values="p_mean").round(3).to_dict("index"))
    print(f"saved → {a.out}, .csv")


if __name__ == "__main__":
    main()
