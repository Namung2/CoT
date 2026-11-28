#!/usr/bin/env python
"""
status probe 방향으로 투영한 스텝별 hidden state 위치 — 성공/실패 궤적을 거리 단위로 본다.

probe 는 z = w·x̃ + b (x̃ = (x − μ)/σ) 를 학습한다. 원 공간에서 "성공 쪽" 단위 방향은 u = (w/σ)/‖w/σ‖ 이고,
s_k·u 는 스텝 k 마지막 토큰 벡터가 그 축에서 어디 있는가 (hidden state 와 같은 단위). 코사인/유클리드는 5120 차원을
다 합쳐 재므로 (전이 노름 ~100) 한 방향에 몰린 성공/실패 차이 (~0.2) 가 묻히는데, 이 축 하나로 재면 보인다.

입력
    --cache       inference/pct_cache.py 캐시 (latent/pct_vectors/<task>/<level>). q = 100 벡터와 prompt_last 를 쓴다.
    --status-run  probing.py --label status run. classifiers/<target>_seed<N>.pkl (u) 와 test_pred.parquet (그 seed 의
                  test 에피소드 — train 에피소드에 투영하면 과적합 때문에 간격이 부풀어서 test 만 쓴다).
    --u-from      fixed (기본): --u-step 의 probe 하나의 u 로 모든 스텝을 잰다 — "궤적이 그 방향으로 이동하는가".
                  per-step: 스텝마다 그 스텝 probe 의 u 로 잰다 — "각 스텝에서 가장 잘 가르는 축에서의 간격".
                  per-step 은 축이 스텝마다 달라 스텝 간 이동(Δ) 은 뜻이 없고 간격만 본다.

그림 (metric/pointwise/figures/<dataset>/probe_proj[_perstep].png)
    위: s_k·u, 파랑 = 성공 에피소드 평균, 빨강 = 실패. 오차막대 = seed 간 std (ddof 1). prompt 마지막 토큰이 있으면
        맨 왼쪽에 "prompt" 로 (생성 전 baseline — 여기서 이미 벌어진 만큼이 문제 난이도).
    아래: 간격 = 성공 평균 − 실패 평균 (± seed std) 과 Cohen d (집단 내 pooled std 로 나눈 것).
CSV  probe_proj[_perstep].csv: step, group, proj_mean, proj_err, n, gap, gap_err, cohen_d, delta(fixed 만: 앞 스텝 대비 이동)

Usage
    python metric/pointwise/probe_proj.py --dataset gsmplus --cache latent/pct_vectors/gsmplus/gsmplus-test \\
        --status-run predict/output/gsmplus_status_bal_pct --u-step step_4
    python metric/pointwise/probe_proj.py --dataset gsmplus --cache ... --status-run ... --u-from per-step
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import ROOT, OUT, COLOR, Q_LAST                 # noqa: E402
from common import load_cache_with_prompt as load_cache     # noqa: E402

GROUPS = {"success": ("success episodes", COLOR["success"]), "failure": ("failure episodes", COLOR["failure"])}
DDOF = 1


# ---------------------------------------------------------------- 캐시: common.load_cache_with_prompt


# ---------------------------------------------------------------- probe 방향

def probe_direction(pkl: Path) -> np.ndarray:
    """pkl (StandardScaler → LogisticRegression) 의 원 공간 단위 방향 u = (w/σ)/‖w/σ‖."""
    clf = pickle.load(open(pkl, "rb"))
    sc, lr = clf.steps[0][1], clf.steps[-1][1]
    w = lr.coef_[0] / sc.scale_
    return (w / np.linalg.norm(w)).astype(np.float32)


def seg_to_target(name: str) -> str:
    return "answer" if name == "answer" else "step_" + name.split()[-1]


def test_episodes(run: Path) -> dict[tuple[str, int], set]:
    """(target, seed) → 그 probe 의 test 에피소드 집합 (q=100 행 기준)."""
    df = pd.read_parquet(run / "test_pred.parquet", columns=["target", "seed", "q", "episode"])
    df = df[df["q"] == Q_LAST]
    return {k: set(g["episode"].astype(str)) for k, g in df.groupby(["target", "seed"])}


# ---------------------------------------------------------------- 집계

def project(X, P, eps, status, seg_names, run: Path, seeds: list[int], u_from: str, u_step: str):
    """seed × 스텝 × 그룹의 투영 평균/표준편차/n. 반환 DataFrame(seed, step, group, mean, std, n)."""
    ep_idx = {e: i for i, e in enumerate(eps)}
    te = test_episodes(run)
    steps = (["prompt"] if P is not None else []) + seg_names
    rows = []
    for s in seeds:
        for name in steps:
            tgt = u_step if u_from == "fixed" else seg_to_target(name if name != "prompt" else seg_names[0])
            pkl = run / "classifiers" / f"{tgt}_seed{s}.pkl"
            if not pkl.is_file():
                continue
            u = probe_direction(pkl)
            idx = np.array([ep_idx[e] for e in te[(tgt, s)] if e in ep_idx])
            V = P[idx] if name == "prompt" else X[idx, seg_names.index(name)]
            ok = ~np.isnan(V[:, 0])
            proj, st = V[ok] @ u, status[idx][ok]
            for g, code in (("success", 1), ("failure", 0)):
                v = proj[st == code]
                if len(v):
                    rows.append(dict(seed=s, step=name, group=g, mean=float(v.mean()), std=float(v.std(ddof=1)), n=len(v)))
    return pd.DataFrame(rows)


def aggregate(m: pd.DataFrame, u_from: str) -> pd.DataFrame:
    steps = list(dict.fromkeys(m["step"]))
    out = []
    for name in steps:
        d = m[m["step"] == name]
        row = dict(step=name)
        for g in GROUPS:
            dg = d[d["group"] == g]
            row[f"{g}_mean"] = dg["mean"].mean()
            row[f"{g}_err"] = dg["mean"].std(ddof=DDOF) if len(dg) > 1 else 0.0
            row[f"{g}_n"] = int(dg["n"].mean().round()) if len(dg) else 0
        gaps = []
        for s, ds in d.groupby("seed"):
            if set(ds["group"]) == set(GROUPS):
                a, b = ds[ds["group"] == "success"].iloc[0], ds[ds["group"] == "failure"].iloc[0]
                pooled = np.sqrt(((a["n"] - 1) * a["std"] ** 2 + (b["n"] - 1) * b["std"] ** 2) / (a["n"] + b["n"] - 2))
                gaps.append((a["mean"] - b["mean"], (a["mean"] - b["mean"]) / pooled if pooled > 0 else np.nan))
        row["gap"] = np.mean([g for g, _ in gaps]) if gaps else np.nan
        row["gap_err"] = np.std([g for g, _ in gaps], ddof=DDOF) if len(gaps) > 1 else 0.0
        row["cohen_d"] = np.nanmean([c for _, c in gaps]) if gaps else np.nan
        out.append(row)
    out = pd.DataFrame(out)
    if u_from == "fixed":                                      # 같은 축이라 스텝 간 이동이 뜻이 있다
        for g in GROUPS:
            out[f"{g}_delta"] = out[f"{g}_mean"].diff()
    return out


# ---------------------------------------------------------------- 그림

def draw(agg: pd.DataFrame, path: Path, title: str, u_label: str):
    steps = agg["step"].tolist()
    x = np.arange(len(steps))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(1.1 * len(steps) + 2.5, 5.6), sharex=True,
                                   gridspec_kw=dict(height_ratios=[2, 1.2], hspace=0.12))
    for g, (label, color) in GROUPS.items():
        ax1.errorbar(x, agg[f"{g}_mean"], yerr=agg[f"{g}_err"], color=color, marker="o", ms=4, lw=1.6, capsize=3, label=label)
    ax1.axhline(0, color="gray", lw=0.6, ls=":")
    ax1.set_ylabel(f"projection on {u_label}\n(hidden-state units)", fontsize=9)
    ax1.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)
    ax1.set_title(title, fontsize=10, pad=26)
    ax1.spines[["top", "right"]].set_visible(False)
    ax2.bar(x, agg["gap"], yerr=agg["gap_err"], color="tab:gray", capsize=3, width=0.6)
    for xi, (gp, cd) in enumerate(zip(agg["gap"], agg["cohen_d"])):
        if not np.isnan(cd):
            ax2.text(xi, gp, f"d={cd:.2f}", ha="center", va="bottom", fontsize=7)
    ax2.axhline(0, color="gray", lw=0.6)
    ax2.set_ylabel("success − failure", fontsize=9)
    ax2.set_xticks(x); ax2.set_xticklabels(steps, fontsize=9)
    ax2.spines[["top", "right"]].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="metric/pointwise/figures/<dataset>/ 폴더 이름")
    ap.add_argument("--cache", type=Path, nargs="+", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--status-run", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 1011])
    ap.add_argument("--u-from", choices=("fixed", "per-step"), default="fixed")
    ap.add_argument("--u-step", default="step_4", help="--u-from fixed 일 때 u 를 가져올 probe target")
    ap.add_argument("--keep-answer", action="store_true", help="answer 구간도 그린다 (기본: 뺌)")
    a = ap.parse_args()

    X, P, eps, status, seg_names = load_cache(a.cache, a.tag)
    if not a.keep_answer and seg_names[-1] == "answer":
        X, seg_names = X[:, :-1], seg_names[:-1]
    m = project(X, P, eps, status, seg_names, a.status_run, a.seeds, a.u_from, a.u_step)
    agg = aggregate(m, a.u_from)

    sfx = "" if a.u_from == "fixed" else "_perstep"
    u_label = f"u({a.u_step})" if a.u_from == "fixed" else "u(step k)"
    out = OUT / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    agg.to_csv(out / f"probe_proj{sfx}.csv", index=False)
    draw(agg, out / f"probe_proj{sfx}.png",
         f"{a.dataset}: hidden state projected on status-probe direction {u_label}, test episodes", u_label)
    print(f"saved → {out}/probe_proj{sfx}.png, .csv")
    cols = ["step", "success_mean", "failure_mean", "gap", "gap_err", "cohen_d", "success_n", "failure_n"]
    if a.u_from == "fixed":
        cols += ["success_delta", "failure_delta"]
    print(agg[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
