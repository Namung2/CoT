#!/usr/bin/env python
"""State formation 통계 모델의 그림.

formation_y_dist.png   y = −log P(step) 의 분포. 패널 = task, 선 = 집단 (세로축 log 눈금).
formation_y_mean.png   step × 위치별 y 평균 (원값). 패널 = task, 가로축 = step 안의 위치, 선 = 집단.
formation_failure.png  failure 의 계수. 패널 = task (가로축 따로). 첫 행 = 공통 모델, 아래 행 = step별 모델의 stepK:failure.
색 = 집단 (실패 navy, 성공 tab:red). 계수 그림은 실패 − 성공의 차이라 검정으로 그린다.
입력  step_probing/raw/<모델>/{formation_y.csv.gz, formation_desc.csv},  step_probing/statistics_analysis/<모델>/{formation_coef.csv, formation_step.csv}
출력  step_probing/statistics_analysis/<모델>/ 의 위 세 그림

Usage (레포 루트)   python analysis/step_probing/statistics_analysis/src/formation_plot.py [모델]      (test/namung/model_formation_plot.py 를 옮긴 것. 경로는 config.py)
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
D = CFG["formation"]; D.mkdir(parents=True, exist_ok=True)
SUCC, FAIL = "tab:red", "navy"
NAME = {"plan": "BabyAI Plan (T = 5)", "decompose": "BabyAI Decompose (T = 5)", "gsmplus": "GSM-Plus (T = 4)", "gsm8k": "GSM8K (T = 4)"}
TASKS = list(NAME); GRP = {"success": ("success episodes", SUCC), "failure": ("failure episodes", FAIL)}
QS = [5, 10, 30, 50, 70, 90, 95, 100]
YDEF = "y = −log P(step)   (P(step) = probability that the step probe's own-step classifier gives to the position;  larger y = read less as its own step)"
NOTE = "test episodes;  one row = episode × step × position (8 positions per step);  P(step) = mean over seeds, clipped to [1e-4, 1]"
STAR = "* p < 0.05, ** p < 0.01, *** p < 0.001 (test of the coefficient given by the model)"
star = lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""

# ---------------------------------------------------------------- formation_y_dist.png
Y = pd.read_csv(CFG["step_raw"] / "formation_y.csv.gz", usecols=["task", "status", "y"])
fig, axes = plt.subplots(1, 4, figsize=(22, 5.2))
for ax, ds in zip(axes, TASKS):
    t = Y[Y.task == ds]
    for st, g in ((1, "success"), (0, "failure")):
        s = t.y[t.status == st]; ax.hist(s, bins=np.linspace(0, 9.3, 63), density=True, histtype="step", color=GRP[g][1], lw=1.6, label=f"{GRP[g][0]} ({len(s):,} rows)")
    ax.set_yscale("log"); ax.set_title(NAME[ds], fontsize=12); ax.set_xlabel("y = −log P(step)", fontsize=10); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
axes[0].set_ylabel("density (log scale)", fontsize=10)
fig.text(0.02, 0.975, "Distribution of y:   " + YDEF, fontsize=11, family="monospace", va="top")
fig.text(0.5, 0.01, NOTE, ha="center", va="bottom", fontsize=9.5, color="#444444")
fig.subplots_adjust(left=0.045, right=0.99, top=0.84, bottom=0.17, wspace=0.18); fig.savefig(D / "formation_y_dist.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- formation_y_mean.png
M = pd.read_csv(CFG["step_raw"] / "formation_desc.csv")
fig, axes = plt.subplots(1, 4, figsize=(26, 5.6))
for ax, ds in zip(axes, TASKS):
    t = M[M.task == ds]; steps = sorted(t.step.unique())
    for g in GRP:
        for i, k in enumerate(steps):
            r = t[(t.group == g) & (t.step == k)].set_index("q").loc[QS]; x = i * (len(QS) + 1) + np.arange(len(QS))
            ax.plot(x, r.y_mean, "-o", ms=3.5, lw=1.5, color=GRP[g][1], label=GRP[g][0] if i == 0 else None)
    for i in range(1, len(steps)): ax.axvline(i * (len(QS) + 1) - 1, color="#dddddd", lw=0.8)
    xt = [i * (len(QS) + 1) + j for i in range(len(steps)) for j in (0, 3, 7)]
    ax.set_xticks(xt); ax.set_xticklabels([f"{QS[j]}" for _ in steps for j in (0, 3, 7)], fontsize=8.5)
    for i, k in enumerate(steps): ax.annotate(f"step {k}", (i * (len(QS) + 1) + 3.5, 1.0), xycoords=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=10)
    ax.set_ylim(bottom=0); ax.set_title(NAME[ds], fontsize=12, pad=22); ax.set_xlabel("position within the step (%)", fontsize=10); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("mean of y = −log P(step)", fontsize=10); axes[0].legend(frameon=False, fontsize=10, loc="upper left")
fig.text(0.02, 0.975, "Mean of y by step and position (raw values):   " + YDEF, fontsize=11, family="monospace", va="top")
fig.text(0.5, 0.01, NOTE + ";  every panel has its own y axis", ha="center", va="bottom", fontsize=9.5, color="#444444")
fig.subplots_adjust(left=0.04, right=0.99, top=0.8, bottom=0.17, wspace=0.16); fig.savefig(D / "formation_y_mean.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- formation_failure.png
C = pd.read_csv(D / "formation_coef.csv").set_index("task"); S = pd.read_csv(D / "formation_step.csv")
fig, axes = plt.subplots(1, 4, figsize=(29, 6.4))
for ax, ds in zip(axes, TASKS):
    s = S[S.task == ds].sort_values("step"); rows = [("all steps\n(common model)", C.loc[ds].beta, C.loc[ds].se, C.loc[ds].p)] + [(f"step {int(r.step)}", r.beta, r.se, r.p) for r in s.itertuples()]
    for i, (lab, b, se, p) in enumerate(rows):
        ax.plot([b - 1.96 * se, b + 1.96 * se], [i, i], color="black", lw=1.6, alpha=0.85); ax.plot(b, i, "o", ms=7, color="black")
        ax.annotate(f"{b:+.4f} ({se:.4f}) {star(p)}", (1.02, i), xycoords=ax.get_yaxis_transform(), va="center", fontsize=9.5, family="monospace")
    ax.axvline(0, color="black", lw=1, ls=(0, (3, 3)), zorder=1); ax.axhline(0.5, color="#dddddd", lw=0.8)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=10); ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(rows) - 0.45, -0.55); ax.margins(x=0.1); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5)); ax.tick_params(axis="x", labelsize=9.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title(f"{NAME[ds]}\nsuccess {int(C.loc[ds].n_success):,} / failure {int(C.loc[ds].n_failure):,} episodes;  step slopes differ: p = {s.p_interaction.iloc[0]:.2g}", fontsize=11)
    ax.set_xlabel("coefficient of failure (y of failure − y of success)", fontsize=10)
fig.text(0.02, 0.975, "Formation model, coefficient of failure:   y = −log P(step)\n"
         "common model:    y ~ 0 + step… + position… + failure + (1 | episode)\n"
         "per-step model:  y ~ 0 + step… + position… + step…:failure + (1 | episode)", fontsize=11, family="monospace", va="top")
fig.text(0.5, 0.01, "coefficient > 0: in failure episodes the positions are read less as their own step.  fitted separately per task (" + NOTE + ");  every panel has its own x axis.\n"
         "point = coefficient, bar = 95% CI, text = coefficient (se).  " + STAR + ".  'step slopes differ' = likelihood-ratio test of the per-step model against the common model",
         ha="center", va="bottom", fontsize=9.5, color="#444444")
fig.subplots_adjust(left=0.06, right=0.925, top=0.74, bottom=0.2, wspace=1.05); fig.savefig(D / "formation_failure.png", dpi=150); plt.close(fig)
print("saved →", D / "formation_y_dist.png", D / "formation_y_mean.png", D / "formation_failure.png")
