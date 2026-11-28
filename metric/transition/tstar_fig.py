#!/usr/bin/env python
"""tstar.py 의 산출물로 "실패 위치 t* 를 어떻게 정했는지" 보여주는 그림 한 장.
위: 실패 에피소드의 t* 분포 (막대) 와 성공 에피소드의 자기 낙폭 step 분포 (선, 참고).
아래: 실패 에피소드를 t* 로 묶어 step 별 평균 P(성공) — 각 묶음이 자기 t* 에서 꺾이는지.
입력: metric/transition/output/<dataset>/tstar/per_episode.csv + 같은 status probe test_pred.parquet (tstar.py 와 같은 규칙으로 P 재구성).
출력: metric/transition/figures/tstar_definition.png
Usage: python metric/transition/tstar_fig.py --dataset plan decompose gsmplus gsm8k
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import TRANSITION_OUT, TRANSITION_OUTPUT, DATASET_NAME, COLOR   # noqa: E402
from tstar import find_pred, load_status_pred, p_matrix                    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=TRANSITION_OUT / "tstar_definition.png")
    a = ap.parse_args()
    n = len(a.dataset)
    fig, axes = plt.subplots(2, n, figsize=(3.9 * n, 5.6))
    axes = np.array(axes).reshape(2, n)
    for j, ds in enumerate(a.dataset):
        pe = pd.read_csv(TRANSITION_OUTPUT / ds / "tstar" / "per_episode.csv")
        T = int(pe["T"].iloc[0])
        F, S = pe[pe.status == "failure"], pe[pe.status == "success"]
        steps = np.arange(2, T + 1)
        ax = axes[0, j]
        hf = F["tstar"].value_counts().reindex(steps, fill_value=0) / len(F)
        hs = S["tstar_own"].dropna().astype(int).value_counts().reindex(steps, fill_value=0) / max(1, S["tstar_own"].notna().sum())
        ax.bar(steps, hf, color=COLOR["failure"], label=f"failure t* (n={len(F)})")
        ax.plot(steps, hs, "o-", color=COLOR["success"], ms=4, label="success own drop (ref.)")
        ax.set_title(f"{DATASET_NAME.get(ds, ds)} (T={T})", fontsize=10)
        ax.set_xticks(steps); ax.set_xlabel("t* (step)"); ax.set_ylim(0, max(hf.max(), hs.max()) * 1.25)
        if j == 0: ax.set_ylabel("fraction of episodes")
        ax.legend(fontsize=7, frameon=False)
        P = p_matrix(load_status_pred(find_pred(ds, None)))
        ax = axes[1, j]
        for t in steps:
            eps = F.loc[F.tstar == t, "episode"]
            if len(eps) < 5: continue
            M = np.stack([P[e][:T] for e in eps])
            m = np.nanmean(M, 0)
            ax.plot(np.arange(1, T + 1), m, "o-", ms=3, label=f"t*={t} (n={len(eps)})")
            ax.plot([t], [m[t - 1]], "k*", ms=8)
        ax.axhline(0.5, color="gray", lw=0.8, ls=":")
        ax.set_xticks(np.arange(1, T + 1)); ax.set_xlabel("step")
        if j == 0: ax.set_ylabel("mean P(success), failure episodes")
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=200); plt.close(fig)
    print(f"saved → {a.out}")


if __name__ == "__main__":
    main()
