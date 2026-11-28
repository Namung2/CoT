#!/usr/bin/env python
"""총 이동거리 L 의 성공·실패 차이를 스텝별로 쪼갠다: 어디서 나는가, 토큰 길이로 설명되는가.

L = Σ_k Euclid_dist_k 이므로  ΔL (실패 − 성공) = Σ_k Δdist_k.  스텝마다:
    mean_s, mean_f, diff = mean_f − mean_s, share = diff / ΔL (그 스텝이 ΔL 에서 차지하는 몫), d (Cohen), p (Welch t)
    diff_adj : 회귀 dist_k ~ fail + len_k 의 fail 계수 — 그 스텝의 토큰 수가 같을 때 남는 거리 차이.  p_adj 는 그 계수의 p.
    len_diff : 그 스텝 토큰 수의 실패 − 성공,  slope_len : 위 회귀의 len_k 기울기 (토큰 1 개당 거리)
    cos_diff : 같은 전이의 코사인 거리 차이 (방향 변화만 본 것)
스텝 수 T 가 다르면 L 을 직접 비교할 수 없으므로 T 층마다 따로 계산한다 (plan, decompose 는 T = 5 한 층).

입력  analysis/raw/<dataset>_episode.csv   (episode_table.py, 전체 에피소드)
출력  analysis/L_decomp/<dataset>.csv  (스텝 행 + 'L' 합계 행)

Usage (레포 루트)   python test/namung/L_decomp.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis/L_decomp"; OUT.mkdir(parents=True, exist_ok=True)


def cmp(s, f):
    sp = np.sqrt(((len(s) - 1) * s.var(ddof=1) + (len(f) - 1) * f.var(ddof=1)) / (len(s) + len(f) - 2))
    return dict(mean_s=s.mean(), mean_f=f.mean(), diff=f.mean() - s.mean(), d=(f.mean() - s.mean()) / sp,
                p=stats.ttest_ind(f, s, equal_var=False).pvalue)


for ds in ("plan", "decompose", "gsmplus", "gsm8k"):
    e = pd.read_csv(ROOT / "analysis/raw" / f"{ds}_episode.csv")
    rows = []
    for T, g in e.groupby("T"):
        s, f = g[g["status"] == 1], g[g["status"] == 0]
        if T < 3 or len(f) < 50:
            continue
        tot = cmp(s["L"], f["L"])
        fail = (g["status"] == 0).astype(float)
        lensum = g[[f"len_{k}" for k in range(2, T + 1)]].sum(axis=1)
        m = sm.OLS(g["L"], sm.add_constant(pd.DataFrame({"fail": fail, "len": lensum}))).fit()
        rows.append(dict(dataset=ds, T=T, step="L", n_s=len(s), n_f=len(f), **tot, share=1.0, diff_adj=m.params["fail"],
                         p_adj=m.pvalues["fail"], len_diff=lensum[fail == 1].mean() - lensum[fail == 0].mean(), slope_len=m.params["len"],
                         cos_diff=np.nan))
        for k in range(2, T + 1):
            c = cmp(s[f"Euclid_dist_{k}"], f[f"Euclid_dist_{k}"])
            m = sm.OLS(g[f"Euclid_dist_{k}"], sm.add_constant(pd.DataFrame({"fail": fail, "len": g[f"len_{k}"]}))).fit()
            rows.append(dict(dataset=ds, T=T, step=k, n_s=len(s), n_f=len(f), **c, share=c["diff"] / tot["diff"],
                             diff_adj=m.params["fail"], p_adj=m.pvalues["fail"],
                             len_diff=f[f"len_{k}"].mean() - s[f"len_{k}"].mean(), slope_len=m.params["len"],
                             cos_diff=f[f"cos_dist_{k}"].mean() - s[f"cos_dist_{k}"].mean()))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"{ds}.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"\n===== {ds}")
    print(out.drop(columns=["dataset"]).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
