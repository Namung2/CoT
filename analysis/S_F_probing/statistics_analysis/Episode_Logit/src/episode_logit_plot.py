#!/usr/bin/env python
"""model_delta.R 결과를 그림과 표로 만든다.

episode_logit.png  Episode-Logit (task 별 로지스틱 회귀) 의 세 계수. 행 = 지표, 열 = task. 칸마다 가로축을 따로 둔다 (지표·task 마다 단위와 흩어짐이 다르다).
tstar_dist.png     모델에 쓴 층에서 실패 에피소드의 t* 가 떨어진 전이의 분포 (막대).
model_delta.md     Episode-Logit 의 표.
가로선 = 95% CI, 별표 = 모델이 낸 계수의 p (* < 0.05, ** < 0.01, *** < 0.001).
step 바이너리가 들어간 Step-LMM, t* drop 의 그림과 표는 삭제했다 (2026-11-23).
입력  S_F_probing/statistics_analysis/Episode_Logit/<모델>/episode_logit_coef.csv,  S_F_probing/statistics_analysis/tstar_drop/<모델>/probe_table/<ds>_tstar.csv

Usage (레포 루트)   python analysis/S_F_probing/statistics_analysis/Episode_Logit/src/episode_logit_plot.py [모델]      (test/namung/model_delta_plot.py 를 옮긴 것. 경로는 config.py)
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
D = CFG["episode_logit"]
B = pd.read_csv(D / "episode_logit_coef.csv")
SUCC, FAIL = "tab:red", "navy"                      # KSC 그림과 같은 색
NAME = {"plan": "BabyAI Plan (T = 5)", "decompose": "BabyAI Decompose (T = 5)", "gsmplus": "GSM-Plus (T = 4)", "gsm8k": "GSM8K (T = 4)"}
TASKS = list(NAME)
STAR = "* p < 0.05, ** p < 0.01, *** p < 0.001 (test of the coefficient given by the model)"
star = lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def clean(ax):
    ax.tick_params(axis="x", labelsize=9.5); ax.spines[["top", "right", "left"]].set_visible(False)


# ---------------------------------------------------------------- episode_logit.png
TERMS = [("L", "L\n(total path length)", ".4f"), ("tortuosity", "tortuosity\n(L / straight distance)", ".3f"), ("mean_theta", "mean_theta\n(mean bend angle, rad)", ".3f")]
fig, axes = plt.subplots(3, 4, figsize=(18, 7.2))
for i, (x, lab, f) in enumerate(TERMS):
    for j, ds in enumerate(TASKS):
        ax, r = axes[i, j], B[(B.task == ds) & (B.term == x)].iloc[0]
        ax.plot([r.beta - 1.96 * r.se, r.beta + 1.96 * r.se], [0, 0], color="black", lw=1.8); ax.plot(r.beta, 0, "o", ms=8, color="black")
        ax.axvline(0, color="black", lw=1, ls=(0, (3, 3)), zorder=1)
        ax.text(0.5, 0.86, f"{r.beta:+{f}} ({r.se:{f}}) {star(r.p)}", transform=ax.transAxes, ha="center", va="center", fontsize=11, family="monospace")
        ax.set_ylim(-1, 1.3); ax.set_yticks([]); ax.margins(x=0.25); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4)); clean(ax)
        ax.annotate("← failure", (0, 0.03), xycoords=ax.get_xaxis_transform(), xytext=(-5, 0), textcoords="offset points", ha="right", va="bottom", fontsize=9, color=FAIL)
        ax.annotate("success →", (0, 0.03), xycoords=ax.get_xaxis_transform(), xytext=(5, 0), textcoords="offset points", ha="left", va="bottom", fontsize=9, color=SUCC)
        if j == 0:
            ax.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=11.5, labelpad=12)
        if i == 0:
            ax.set_title(f"{NAME[ds]}\nsuccess {int(r.n_success):,} / failure {int(r.n_fail):,}", fontsize=11.5, pad=10)
        ax.set_xlabel(f"β of {x} (per 1 raw unit)", fontsize=9.5)
fig.text(0.02, 0.975, "Episode-Logit — logistic regression, fitted separately per task (no random effect)\nsuccess ~ L + tortuosity + mean_theta", fontsize=11.5, family="monospace", va="top")
fig.text(0.5, 0.01, f"one fit per column, one predictor per row; every cell has its own x axis.  point = β (log-odds of success per 1 raw unit), bar = 95% CI, text = β (se).  {STAR}",
         ha="center", va="bottom", fontsize=9.5, color="#444444")
fig.subplots_adjust(left=0.13, right=0.99, top=0.8, bottom=0.12, hspace=0.8, wspace=0.14); fig.savefig(D / "episode_logit.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- tstar_dist.png: 모델에 쓴 층에서 실패 에피소드의 t* 가 어느 전이에 떨어졌는가 (KSC 막대 양식)
TSEL = {"plan": 5, "decompose": 5, "gsmplus": 4, "gsm8k": 4}; FS = 14; PT = CFG["tstar"] / "probe_table"
fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), sharey=True)
for ax, (ds, Tn) in zip(axes, TSEL.items()):
    t = pd.read_csv(PT / f"{ds}_tstar.csv"); t = t[t["T"] == Tn]; tot = t.n_f.sum()
    g = t[t.tstar.astype(str) != "none"].copy(); g["k"] = g.tstar.astype(int); g = g.sort_values("k")
    none = int(t.loc[t.tstar.astype(str) == "none", "n_f"].sum())
    xs = list(range(len(g) + 1)); hs = list(100 * g.n_f / tot) + [100 * none / tot]; ns = list(g.n_f.astype(int)) + [none]
    ax.bar(xs[:-1], hs[:-1], width=0.6, color=FAIL, alpha=0.85); ax.bar(xs[-1:], hs[-1:], width=0.6, color="#9a9a9a", alpha=0.85)
    for x, h, n in zip(xs, hs, ns):
        ax.text(x, h + 0.8, f"{h:.1f}%\n({n:,})", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(xs); ax.set_xticklabels([f"S{k - 1}→S{k}" for k in g.k] + ["no drop"], fontsize=FS - 3)
    ax.set_title(f"{NAME[ds]}\n{int(tot):,} failure episodes", fontsize=FS - 1); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="y", labelsize=FS - 3)
    ax.set_xlabel("transition into t*", fontsize=FS - 2)
axes[0].set_ylabel("share of failure episodes (%)", fontsize=FS - 2); axes[0].set_ylim(0, 58)
fig.suptitle("Where the failure point t* falls:  t* = step with the largest drop of the probe's P(success) within a failure episode  (test episodes)", fontsize=FS - 2)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(D / "tstar_dist.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- model_delta.md
ps = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"
st = lambda p: " \\*\\*\\*" if p < 0.001 else " \\*\\*" if p < 0.01 else " \\*" if p < 0.05 else ""
o = ["# 교수님 2차 코멘트 반영 (model_delta.R)", "", "task 마다 따로 적합. plan, decompose 는 T = 5, gsmplus, gsm8k 는 T = 4 에피소드. 괄호는 se.",
     "별표는 모델이 낸 그 계수의 p: \\* p < 0.05, \\*\\* p < 0.01, \\*\\*\\* p < 0.001.", "",
     "## Episode-Logit — task 별 로지스틱 회귀", "", "```", "success ~ L + tortuosity + mean_theta        (random effect 없음)", "```", "", "[episode_logit.png]", "",
     "| task | 성공 | 실패 | L β (se) | p | tortuosity β (se) | p | mean_theta β (se) | p |", "|---|---|---|---|---|---|---|---|---|"]
for ds in TASKS:
    g = B[B.task == ds].set_index("term"); r0 = g.iloc[0]
    o.append(f"| {ds} | {int(r0.n_success):,} | {int(r0.n_fail):,} | " + " | ".join(f"{g.loc[t].beta:+{f}} ({g.loc[t].se:{f}}){st(g.loc[t].p)} | {ps(g.loc[t].p)}" for t, _, f in TERMS) + " |")
(D / "model_delta.md").write_text("\n".join(o) + "\n")
print("saved →", D)
