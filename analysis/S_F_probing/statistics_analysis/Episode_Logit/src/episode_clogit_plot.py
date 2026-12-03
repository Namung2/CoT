#!/usr/bin/env python
"""Episode-Logit 쌍 버전 (조건부 로지스틱, episode_clogit.R) 의 그림. episode_logit.png 와 같은 양식.

episode_clogit.png  행 = 지표, 열 = task. 칸마다 가로축을 따로 둔다 (지표·task 마다 단위와 흩어짐이 다르다).
                    검정 (채운 점) = 조건부 로지스틱 (문항을 층으로 묶음).  회색 (빈 점) = 기존 Episode-Logit (episode_logit_coef.csv).
                    두 적합은 같은 에피소드를 쓴다. 다른 것은 strata(문항) 항이 있는가뿐이다 (회색은 어느 성공과 어느 실패가 같은 문항인지를 쓰지 않는다).
                    점 = β, 가로선 = 95% CI, 글자 = β (se), 별표 = 모델이 낸 계수의 p (* < 0.05, ** < 0.01, *** < 0.001).
입력  S_F_probing/statistics_analysis/Episode_Logit/<모델>/episode_clogit_coef.csv, episode_logit_coef.csv
출력  S_F_probing/statistics_analysis/Episode_Logit/<모델>/episode_clogit.png

Usage (레포 루트)   python analysis/S_F_probing/statistics_analysis/Episode_Logit/src/episode_clogit_plot.py [모델]
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "config.py").exists())))      # analysis/ (config.py)
from config import paths_from_argv  # noqa: E402
CFG = paths_from_argv()
D = CFG["episode_logit"]
C, B = pd.read_csv(D / "episode_clogit_coef.csv"), pd.read_csv(D / "episode_logit_coef.csv")
SUCC, FAIL, GREY = "tab:red", "navy", "#8a8a8a"       # KSC 그림과 같은 색
NAME = {"plan": "BabyAI Plan (T = 5)", "decompose": "BabyAI Decompose (T = 5)", "gsmplus": "GSM-Plus (T = 4)", "gsm8k": "GSM8K (T = 4)"}
TASKS = list(NAME)
STAR = "* p < 0.05, ** p < 0.01, *** p < 0.001 (test of the coefficient given by the model)"
star = lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
TERMS = [("L", "L\n(total path length)", ".4f"), ("tortuosity", "tortuosity\n(L / straight distance)", ".3f"), ("mean_theta", "mean_theta\n(mean bend angle, rad)", ".3f")]
ROWS = [(C, 0.45, "black", "black", "strata(question)"), (B, -0.45, GREY, "white", "no strata       ")]      # (표, y, 색, 점 안쪽 색, 이름)

fig, axes = plt.subplots(3, 4, figsize=(18, 8.8))
for i, (x, lab, f) in enumerate(TERMS):
    for j, ds in enumerate(TASKS):
        ax = axes[i, j]
        for T, y, col, face, nm in ROWS:
            r = T[(T.task == ds) & (T.term == x)].iloc[0]
            ax.plot([r.beta - 1.96 * r.se, r.beta + 1.96 * r.se], [y, y], color=col, lw=1.8)
            ax.plot(r.beta, y, "o", ms=8, color=col, markerfacecolor=face, markeredgewidth=1.6)
            ax.text(0.5, 0.93 if y > 0 else 0.44, f"{nm} {r.beta:+{f}} ({r.se:{f}}) {star(r.p)}", transform=ax.transAxes, ha="center", va="center", fontsize=10, family="monospace", color=col, bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=5)
        ax.axvline(0, color="black", lw=1, ls=(0, (3, 3)), zorder=1)
        ax.set_ylim(-1.3, 1.5); ax.set_yticks([]); ax.margins(x=0.25); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.tick_params(axis="x", labelsize=9.5); ax.spines[["top", "right", "left"]].set_visible(False)
        ax.annotate("← failure", (0, 0.02), xycoords=ax.get_xaxis_transform(), xytext=(-5, 0), textcoords="offset points", ha="right", va="bottom", fontsize=9, color=FAIL)
        ax.annotate("success →", (0, 0.02), xycoords=ax.get_xaxis_transform(), xytext=(5, 0), textcoords="offset points", ha="left", va="bottom", fontsize=9, color=SUCC)
        if j == 0:
            ax.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=11.5, labelpad=12)
        if i == 0:
            ax.set_title(f"{NAME[ds]}\n{int(C[C.task == ds].n_pair.iloc[0]):,} pairs", fontsize=11.5, pad=10)
        ax.set_xlabel(f"β of {x} (per 1 raw unit)", fontsize=9.5)
fig.text(0.02, 0.985, "Episode-Logit, paired — conditional logistic regression, fitted separately per task.  pair = 1 success + 1 failure of the same question\n"
                      "black: success ~ L + tortuosity + mean_theta + strata(question)\n"
                      "grey : success ~ L + tortuosity + mean_theta\n"
                      "both fits use the same episodes.  grey is the ordinary logistic regression: it does not use which success and which failure come from the same question",
         fontsize=11.5, family="monospace", va="top")
fig.text(0.5, 0.01, f"one fit per column, one predictor per row; every cell has its own x axis.  point = β (log-odds of success per 1 raw unit), bar = 95% CI, text = β (se).  {STAR}",
         ha="center", va="bottom", fontsize=9.5, color="#444444")
fig.subplots_adjust(left=0.13, right=0.99, top=0.78, bottom=0.11, hspace=0.75, wspace=0.14); fig.savefig(D / "episode_clogit.png", dpi=150); plt.close(fig)
print("saved →", D / "episode_clogit.png")
