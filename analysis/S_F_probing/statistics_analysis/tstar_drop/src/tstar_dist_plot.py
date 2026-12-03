#!/usr/bin/env python
"""실패 에피소드의 실패 지점 t* 분포를 막대그래프로. 색·양식은 KSC 그림 (failure = navy).

t* = 에피소드 안에서 status probe 의 P(성공) 이 가장 크게 떨어진 스텝 (probe_table.py 가 계산해 둔 값).
패널 = task × 스텝 수 T, 가로 = t* (스텝 번호; none = 떨어진 스텝 없음), 세로 = 그 t* 를 가진 실패 에피소드의 비율, 막대 위 = 에피소드 수.
실패 에피소드 50 개 미만인 층은 뺀다.
입력  S_F_probing/statistics_analysis/tstar_drop/<모델>/probe_table/<dataset>_tstar.csv
출력  S_F_probing/statistics_analysis/tstar_drop/<모델>/probe_table/tstar_dist.png

Usage (레포 루트)   python analysis/S_F_probing/statistics_analysis/tstar_drop/src/tstar_dist_plot.py [모델]      (test/namung/tstar_dist_plot.py 를 옮긴 것. 경로는 config.py)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "config.py").exists())))      # analysis/ (config.py)
from config import PRED, ROOT, paths_from_argv  # noqa: E402
CFG = paths_from_argv()
D = CFG["tstar"] / "probe_table"
DATASET_NAME = {"plan": "BabyAI Plan", "decompose": "BabyAI Decompose", "gsm8k": "GSM8K", "gsmplus": "GSM-Plus"}
FS = 14

P = []
for ds in ("plan", "decompose", "gsmplus", "gsm8k"):
    t = pd.read_csv(D / f"{ds}_tstar.csv")
    P += [(ds, T, g) for T, g in t.groupby("T") if g["n_f"].sum() >= 50]
fig, axes = plt.subplots(2, 5, figsize=(21, 7.4))
for ax, (ds, T, g) in zip(axes.ravel(), P):
    g = g[(g["tstar"].astype(str) != "none") | (g["n_f"] > 0)]
    lab = ["none" if str(k) == "none" else f"S{k}" for k in g["tstar"]]
    ax.bar(range(len(g)), g["share_f"], 0.6, color="navy", alpha=0.85)
    for i, (n, s) in enumerate(zip(g["n_f"], g["share_f"])):
        ax.text(i, s + 0.01, f"{int(n):,}", ha="center", va="bottom", fontsize=FS - 4)
    ax.set_xticks(range(len(g))); ax.set_xticklabels(lab, fontsize=FS - 1)
    ax.set_ylim(0, 0.6); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.2))
    ax.tick_params(axis="y", labelsize=FS - 2); ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel("share of failure episodes", fontsize=FS - 2); ax.set_xlabel("t* (step with the largest drop in P(success))", fontsize=FS - 4)
    ax.set_title(DATASET_NAME[ds] + (f", T = {T}" if ds.startswith("gsm") else "") + f"  (n={int(g['n_f'].sum()):,})", fontsize=FS)
for ax in axes.ravel()[len(P):]:
    ax.set_visible(False)
fig.tight_layout()
fig.savefig(D / "tstar_dist.png", dpi=150); plt.close(fig)
print("saved →", D / "tstar_dist.png")
