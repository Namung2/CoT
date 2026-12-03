#!/usr/bin/env python
"""tstar_align_metrics.py 의 τ 별 평균을 그림으로. 색·양식은 KSC 그림 (success = tab:red, failure = navy) 에 맞춘다.

행 = 지표, 열 = task × 스텝 수 T.  가로 = τ (= 위치 − t*; 0 이 실패 지점), 세로 = 그 위치의 지표 평균.
파란 선 = 실패 에피소드 (실제 t*), 빨간 선 = 성공 에피소드 (가짜 t*), 띠 = 95% CI (1.96·sd/√n), 세로 점선 = τ = 0.
n 이 10 미만인 점은 그리지 않는다.
입력  S_F_probing/statistics_analysis/tstar_drop/<모델>/tstar_align/metrics_curve.csv
출력  S_F_probing/statistics_analysis/tstar_drop/<모델>/tstar_align/metrics_curve.png

Usage (레포 루트)   python analysis/S_F_probing/statistics_analysis/tstar_drop/src/tstar_align_metrics_plot.py [모델]      (test/namung/tstar_align_metrics_plot.py 를 옮긴 것. 경로는 config.py)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "config.py").exists())))      # analysis/ (config.py)
from config import PRED, ROOT, paths_from_argv  # noqa: E402
CFG = paths_from_argv()
D = CFG["tstar"] / "tstar_align"
COLOR = {"success": "tab:red", "failure": "navy"}
LABEL = {"failure": "failure (real t*)", "success": "success (pseudo t*)"}
DATASET_NAME = {"plan": "BabyAI Plan", "decompose": "BabyAI Decompose", "gsm8k": "GSM8K", "gsmplus": "GSM-Plus"}
YL = {"cos_dist": "cosine distance", "align": "align", "theta": "theta (rad)", "norm": "norm", "len": "len (tokens)"}
FS = 13

c = pd.read_csv(D / "metrics_curve.csv"); c = c[c["n"] >= 10]
cols = list(c.groupby(["dataset", "N"], sort=False).groups); mets = list(YL)
multi = {ds for ds, _ in cols if sum(k[0] == ds for k in cols) > 1}
fig, axes = plt.subplots(len(mets), len(cols), figsize=(3.3 * len(cols), 2.6 * len(mets)), squeeze=False)
for i, m in enumerate(mets):
    for j, (ds, N) in enumerate(cols):
        ax = axes[i, j]; g = c[(c["dataset"] == ds) & (c["N"] == N) & (c["metric"] == m)]
        for st in ("failure", "success"):
            r = g[g["group"] == st].sort_values("tau"); ci = 1.96 * r["sd"] / np.sqrt(r["n"])
            ax.fill_between(r["tau"], r["mean"] - ci, r["mean"] + ci, color=COLOR[st], alpha=0.18, lw=0)
            ax.plot(r["tau"], r["mean"], "-o", color=COLOR[st], lw=1.8, ms=4.5, label=LABEL[st])
        ax.axvline(0, color="black", lw=1, ls=(0, (3, 3)))
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1)); ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4))
        ax.tick_params(labelsize=FS - 3); ax.spines[["top", "right"]].set_visible(False)
        if i == 0:
            ax.set_title(DATASET_NAME[ds] + (f", T = {N}" if ds in multi else ""), fontsize=FS)
        if j == 0:
            ax.set_ylabel(YL[m], fontsize=FS - 1)
        if i == len(mets) - 1:
            ax.set_xlabel("τ = position − t*", fontsize=FS - 2)
        if i == 0 and j == 0:
            ax.legend(frameon=False, fontsize=FS - 4, loc="best", handlelength=1.4)
fig.tight_layout()
fig.savefig(D / "metrics_curve.png", dpi=140); plt.close(fig)
print("saved →", D / "metrics_curve.png")
