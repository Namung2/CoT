#!/usr/bin/env python
"""Step-LMM v2 각도 버전 (t* drop; y, 거리, 각도를 전이 두 개 단위로 맞춘 식) 의 그림. 창마다 따로 저장한다.

step_lmm_angle_prev.png   앞쪽 창  t*−2 → t*−1 → t*
step_lmm_angle_next.png   뒤쪽 창  t*−1 → t* → t*+1
                          위 줄 = Euclid_sum_z 의 계수, 아래 줄 = theta_z 의 계수.  패널 = task (가로축 따로), 행 = 집단 (실패 navy, 성공 tab:red).
                          점 = 계수, 가로선 = 95% CI, 글자 = 계수 (se), 별표 = 모델이 낸 그 계수의 p, n = 그 적합에 들어간 t* drop 에피소드 수.
입력  S_F_probing/statistics_analysis/Step_LMM/<모델>/step_lmm_angle.csv   (test/namung/model_delta_v2_angle.R)
출력  S_F_probing/statistics_analysis/Step_LMM/<모델>/step_lmm_angle_prev.png, step_lmm_angle_next.png

Usage (레포 루트)   python analysis/S_F_probing/statistics_analysis/Step_LMM/src/step_lmm_angle_plot.py [모델]      (test/namung/model_delta_plot_v2_angle.py 를 옮긴 것. 경로는 config.py)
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
D = CFG["step_lmm"]
SUCC, FAIL = "tab:red", "navy"
NAME = {"plan": "BabyAI Plan (T = 5)", "decompose": "BabyAI Decompose (T = 5)", "gsmplus": "GSM-Plus (T = 4)", "gsm8k": "GSM8K (T = 4)"}
GRP = {"failure": ("failure episodes", FAIL), "success": ("success episodes", SUCC)}
TERM = {"Euclid_sum_z": "β of Euclid_sum_z   (y2 in sd per 1 sd of summed distance)", "theta_z": "β of theta_z   (y2 in sd per 1 sd of bend angle)"}
WIN = {"prev": ("t*−2 → t*−1 → t*", "a = t*−2, b = t*−1, c = t*", "episodes whose t* is the first transition (1→2) are left out"),
       "next": ("t*−1 → t* → t*+1", "a = t*−1, b = t*, c = t*+1", "episodes whose t* is the last transition are left out")}
star = lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""

O = pd.read_csv(D / "step_lmm_angle.csv").set_index(["window", "task", "group", "term"])
for wn, (wtxt, abc, drop) in WIN.items():
    fig, axes = plt.subplots(2, 4, figsize=(21, 8.6))
    for row, (tm, xlab) in zip(axes, TERM.items()):
        for ax, ds in zip(row, NAME):
            for i, (g, (lab, col)) in enumerate(GRP.items()):
                r = O.loc[(wn, ds, g, tm)]
                ax.plot([r.beta - 1.96 * r.se, r.beta + 1.96 * r.se], [i, i], color=col, lw=1.6, alpha=0.85); ax.plot(r.beta, i, "o", ms=7.5, color=col)
                ax.text(0.5, 1.2 - i * 0.09, f"{r.beta:+.4f} ({r.se:.4f}) {star(r.p)}   n = {int(r.n_rows):,}", transform=ax.transAxes, ha="center", va="center",
                        fontsize=9.5, family="monospace", color=col)
            ax.axvline(0, color="black", lw=1, ls=(0, (3, 3)), zorder=1)
            ax.set_yticks(range(len(GRP))); ax.set_yticklabels([v[0] for v in GRP.values()] if ax is row[0] else [], fontsize=10.5); ax.tick_params(axis="y", length=0)
            ax.set_ylim(1.5, -0.5); ax.margins(x=0.12); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5)); ax.tick_params(axis="x", labelsize=9.5)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.set_title(NAME[ds], fontsize=12, pad=46); ax.set_xlabel(xlab, fontsize=10)
        row[0].annotate(tm, (0, 1.62), xycoords="axes fraction", fontsize=11.5, family="monospace", fontweight="bold", va="bottom")
    fig.text(0.02, 0.985, f"Step-LMM v2 on t* drop with the bend angle, window {wtxt}   ({abc})\n"
             "y2 = −(log P_c − log P_a),   Euclid_sum = ‖v_b − v_a‖ + ‖v_c − v_b‖,   theta = angle(v_b − v_a, v_c − v_b)   (all three from the same two transitions a → b → c)\n"
             "y2_z ~ 1 + Euclid_sum_z + theta_z + (1 | transition),   _z = (value − mean) / sd  (mean and sd over all rows of the task in this window, success + failure)\n"
             "β > 0: a longer move / a sharper bend goes with a larger drop of the probe's P(success) over the two transitions", fontsize=11, family="monospace", va="top")
    fig.text(0.5, 0.008, f"one row = one episode (the window around its t*).  t* drop = episodes where, at t* (largest drop of P), P goes from ≥ 0.5 to < 0.5;  {drop}.\n"
             "transition in (1 | transition) = the t* transition.  fitted separately per task and per group (test episodes);  every panel has its own x axis.  "
             "point = β, bar = 95% CI, text = β (se), n = episodes in the fit.\n"
             "* p < 0.05, ** p < 0.01, *** p < 0.001 (test of the coefficient given by the model)", ha="center", va="bottom", fontsize=9.5, color="#444444")
    f = D / f"step_lmm_angle_{wn}.png"
    fig.subplots_adjust(left=0.1, right=0.99, top=0.73, bottom=0.15, wspace=0.1, hspace=1.25); fig.savefig(f, dpi=150); plt.close(fig)
    print("saved →", f)
