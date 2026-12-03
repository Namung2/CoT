#!/usr/bin/env python
"""Step-LMM v2 (t* drop; 성공·실패 따로 적합, 전이 random effect; 거리 항 하나) 의 그림. 원값과 표준화를 따로 저장한다.

step_lmm_raw.png   원값    y   ~ 1 + Euclid_dist + (1 | transition)
step_lmm_z.png     표준화  y_z ~ 1 + Euclid_z    + (1 | transition)
                   패널 = task (가로축 따로), 행 = 집단 (실패 navy, 성공 tab:red). 거리 항의 계수.
                   점 = 계수, 가로선 = 95% CI, 글자 = 계수 (se), 별표 = 모델이 낸 그 계수의 p, n = t* drop 에피소드 수.
                   검은 글자 = 성공·실패 계수의 차이 검정 (β_실패 − β_성공 (se), z, p;  H0: β_실패 = β_성공).
입력  S_F_probing/statistics_analysis/Step_LMM/<모델>/step_lmm.csv, step_lmm_diff.csv   (test/namung/model_delta_v2.R)
출력  S_F_probing/statistics_analysis/Step_LMM/<모델>/step_lmm_raw.png, step_lmm_z.png (차이 검정 포함),  step_lmm_raw_nodiff.png, step_lmm_z_nodiff.png (차이 검정 뺀 것),  step_lmm_zg.png (집단별 표준화, 차이 검정 없음)

Usage (레포 루트)   python analysis/S_F_probing/statistics_analysis/Step_LMM/src/step_lmm_plot.py [모델]      (test/namung/model_delta_plot_v2.py 를 옮긴 것. 경로는 config.py)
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
# scale: (제목, 식, 가로축, 글자 형식, 계수 설명)
SC = {"raw": ("raw values", "y ~ 1 + Euclid_dist + (1 | transition)", "β of Euclid_dist   (change of y per 1 unit of distance)", "{:+.6f} ({:.6f})",
              "β = change of y per 1 unit of distance"),
      "z": ("standardized", "y_z ~ 1 + Euclid_z + (1 | transition),   _z = (value − mean) / sd  (mean and sd over all t* drop rows of the task, success + failure)", "β of Euclid_z   (change of y in sd per 1 sd of distance)",
            "{:+.4f} ({:.4f})", "β = change of y in sd per 1 sd of distance"),
      "zg": ("standardized within each group", "y_zg ~ 1 + Euclid_zg + (1 | transition),   _zg = (value − mean) / sd  (mean and sd within each fit: task × group;  the unit differs between failure and success)",
             "β of Euclid_zg   (change of y in sd per 1 sd of distance)", "{:+.4f} ({:.4f})", "β = change of y in sd per 1 sd of distance (sd of that group)")}
star = lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""

O = pd.read_csv(D / "step_lmm.csv").set_index(["scale", "task", "group"]); DF = pd.read_csv(D / "step_lmm_diff.csv").set_index(["scale", "task"])
for sc, (ttl, form, xlab, fmt, bdef) in SC.items():
  for diff in ((False,) if sc == "zg" else (True, False)):   # 차이 검정을 넣은 그림과 뺀 그림 (_nodiff). zg 는 단위가 달라 차이 검정 없음
    fig, axes = plt.subplots(1, 4, figsize=(21, 5.8 if diff else 5.2))
    for ax, ds in zip(axes, NAME):
        for i, (g, (lab, col)) in enumerate(GRP.items()):
            r = O.loc[(sc, ds, g)]
            ax.plot([r.beta - 1.96 * r.se, r.beta + 1.96 * r.se], [i, i], color=col, lw=1.6, alpha=0.85); ax.plot(r.beta, i, "o", ms=7.5, color=col)
            ax.text(0.5, (1.32 if diff else 1.2) - i * 0.09, fmt.format(r.beta, r.se) + f" {star(r.p)}   n = {int(r.n_rows):,}", transform=ax.transAxes, ha="center", va="center",
                    fontsize=9.5, family="monospace", color=col)
        if diff:
            q = DF.loc[(sc, ds)]
            ax.text(0.5, 1.075, "failure − success: " + fmt.format(q["diff"], q.se_diff) + f"\nz = {q.z:+.2f},  p = {q.p:.2f} {star(q.p)}", transform=ax.transAxes, ha="center", va="center",
                    fontsize=9.5, family="monospace", color="black")
        ax.axvline(0, color="black", lw=1, ls=(0, (3, 3)), zorder=1)
        ax.set_yticks(range(len(GRP))); ax.set_yticklabels([v[0] for v in GRP.values()] if ax is axes[0] else [], fontsize=10.5); ax.tick_params(axis="y", length=0)
        ax.set_ylim(1.5, -0.5); ax.margins(x=0.12); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5)); ax.tick_params(axis="x", labelsize=9.5)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_title(NAME[ds], fontsize=12, pad=62 if diff else 46); ax.set_xlabel(xlab, fontsize=10)
    fig.text(0.02, 0.975, f"Step-LMM v2 on t* drop, {ttl} (one distance term, transition as a random effect; no step dummies, no episode random effect)\n"
             "y = −(log P_t* − log P_{t*−1}),   Euclid_dist = ‖v_t* − v_{t*−1}‖   (both from the same single transition t*−1 → t*)\n"
             f"{form}\n"
             f"{bdef};   β > 0: among t* drop transitions, a longer move goes with a larger drop of the probe's P(success)", fontsize=11, family="monospace", va="top")
    fig.text(0.5, 0.012, "one row = one episode (its t* transition).  t* drop = episodes where, at t* (largest drop of P), P goes from ≥ 0.5 to < 0.5.\n"
             "fitted separately per task and per group (test episodes);  every panel has its own x axis.  point = β, bar = 95% CI, text = β (se), n = t* drop episodes.  "
             "* p < 0.05, ** p < 0.01, *** p < 0.001 (test of the coefficient given by the model)"
             + ("\nblack text = test of the difference of the two coefficients (H0: β_failure = β_success):  difference (se),  z = difference / sqrt(se_failure² + se_success²),  two-sided p" if diff else ""),
             ha="center", va="bottom", fontsize=9.5, color="#444444")
    f = D / f"step_lmm_{sc}{'' if diff or sc == 'zg' else '_nodiff'}.png"
    fig.subplots_adjust(left=0.1, right=0.99, top=0.56 if diff else 0.58, bottom=0.24 if diff else 0.22, wspace=0.1); fig.savefig(f, dpi=150); plt.close(fig)
    print("saved →", f)
