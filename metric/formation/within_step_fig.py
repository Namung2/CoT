#!/usr/bin/env python
"""within_step.py 의 위치별 요약(within_step_pos_mean.csv)을 그린다. 다시 계산하지 않는다.

그림 (metric/formation/figures/<dataset>/within_step_pos.png)
    행 = 지표 (euclid, theta, cos, align — 단위가 달라 지표마다 축을 따로 둔다), 열 = 스텝.
    x = 스텝 안 위치 q = 5, 10, …, 100 (%). 각 q 는 그 지점의 토큰 하나의 값이다 (구간 평균이 아니다).
    y = test 에피소드들의 평균. success (빨강), failure (진파랑) — common.COLOR.
    같은 지표(행) 안에서는 y 축을 공유한다. 검정은 넣지 않는다.
    값이 있는 에피소드 수가 --min-n (기본 30) 보다 적은 점은 그리지 않는다.

Usage (레포 루트)
    python metric/formation/within_step_fig.py --dataset gsm8k gsmplus plan decompose
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "metric"))
from common import COLOR, DATASET_NAME          # noqa: E402

YLABEL = {"euclid": "euclid  ‖x_j − x_{j−1}‖", "theta": "theta (rad)", "cos": "cos  1 − cos(x_{j−1}, x_j)", "align": "align  cos(dx_j, D)"}
STATUS = {1: "success", 0: "failure"}


def draw(dataset: str, min_n: int, with_answer: bool) -> Path:
    m = pd.read_csv(ROOT / "metric" / "formation" / "output" / dataset / "within_step_pos_mean.csv")
    steps = sorted(s for s in m["step"].unique() if s != "answer") + (["answer"] if with_answer else [])
    fig, axes = plt.subplots(len(YLABEL), len(steps), figsize=(3.0 * len(steps), 2.4 * len(YLABEL)), sharex=True, sharey="row", squeeze=False)
    for r, metric in enumerate(YLABEL):
        for c, step in enumerate(steps):
            ax = axes[r, c]
            for st, name in STATUS.items():
                d = m[(m["step"] == step) & (m["status"] == st) & (m[f"{metric}_n"] >= min_n)].sort_values("q")
                ax.plot(d["q"], d[f"{metric}_mean"], marker="o", ms=2.5, lw=1.2, color=COLOR[name], label=name)
            ax.grid(alpha=0.3)
            if r == 0:
                n = {name: int(m[(m["step"] == step) & (m["status"] == st)]["euclid_n"].max()) for st, name in STATUS.items()}
                ax.set_title(f"{step.replace('_', ' ')}\nS {n['success']:,} / F {n['failure']:,}", fontsize=9)
            if c == 0:
                ax.set_ylabel(YLABEL[metric], fontsize=8)
            if r == len(YLABEL) - 1:
                ax.set_xlabel("position in step q (%)", fontsize=8)
                ax.set_xticks(range(10, 101, 10))
            ax.tick_params(labelsize=7)
    axes[0, -1].legend(fontsize=7, loc="best")
    fig.suptitle(f"{DATASET_NAME[dataset]} — within-step token trajectory (test episodes, mean over episodes)", fontsize=10)
    fig.tight_layout()
    out = ROOT / "metric" / "formation" / "figures" / dataset
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "within_step_pos.png", dpi=150); plt.close(fig)
    return out / "within_step_pos.png"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", nargs="+", required=True, choices=list(DATASET_NAME))
    ap.add_argument("--min-n", type=int, default=30)
    ap.add_argument("--with-answer", action="store_true", help="answer 구간도 열로 그린다")
    a = ap.parse_args()
    for d in a.dataset:
        print(draw(d, a.min_n, a.with_answer))


if __name__ == "__main__":
    main()
