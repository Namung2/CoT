#!/usr/bin/env python
"""실패 지점 t* 로 정렬한 전이 거리: t* 로 들어온 전이가 같은 에피소드의 다른 전이보다 큰가.

metric/pointwise/distance_test.py (KSC 제출본, 수정하지 않음) 의 출력을 그대로 읽어 표로 옮기고, 같은 t* 로 Euclid 거리 버전을 추가로 계산한다.
    t*      = argmin_k (P_k − P_{k−1}) — 에피소드 안에서 P(success) 가 가장 크게 떨어진 스텝 (distance_test.py 가 정한 값을 그대로 쓴다)
    성공 대조 = 성공 에피소드에는 "실패 지점" 이 없으므로, 스텝 수가 같은 실패 에피소드들의 t* 분포에서 뽑은 가짜 t* (per_episode.csv 의 tstar, pseudo = True)
    τ       = k − t*.  τ = 0 이 t* 로 들어온 전이 (스텝 t*−1 → t*), τ = −1 이 그 직전 전이, τ = +1 이 그 다음 전이
    e       = (t* 전이의 거리) − (같은 에피소드의 나머지 전이 거리 평균).  e > 0 이면 실패 지점의 전이가 더 크다.
    p       = e 에 대한 Wilcoxon signed-rank 양측 (보정 없음)
거리  cos_dist    : distance_test.py 출력 그대로 (aligned_curve.csv, summary.json)
      Euclid_dist : S_F_probing/raw/<모델>/<dataset>_{success,failure}.csv 의 값을 같은 t* 로 정렬해 여기서 계산

입력  /dataset/cot/metric/pointwise/output/distance_test/<dataset>/{per_episode.csv, aligned_curve.csv, summary.json}
      S_F_probing/raw/<모델>/<dataset>_{success,failure}.csv
출력  S_F_probing/statistics_analysis/tstar_drop/<모델>/tstar_align/<dataset>_curve.csv (τ 별 평균), <dataset>_within.csv (e 요약), <dataset>.md

Usage (레포 루트)   python analysis/S_F_probing/statistics_analysis/tstar_drop/src/tstar_align.py [모델]      (test/namung/tstar_align.py 를 옮긴 것. 경로는 config.py)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "config.py").exists())))      # analysis/ (config.py)
from config import PRED, ROOT, paths_from_argv  # noqa: E402
CFG = paths_from_argv()
SRC = CFG["distance_test"]
OUT = CFG["tstar"] / "tstar_align"; OUT.mkdir(parents=True, exist_ok=True)
TAU = range(-3, 3)


def pstr(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


for ds in ("plan", "decompose", "gsmplus", "gsm8k"):
    pe = pd.read_csv(SRC / ds / "per_episode.csv")
    ac = pd.read_csv(SRC / ds / "aligned_curve.csv")
    sm = json.load(open(SRC / ds / "summary.json"))
    raw = pd.concat([pd.read_csv(CFG["raw"] / f"{ds}_{s}.csv") for s in ("success", "failure")])
    raw["key"] = raw["episode"].str.split("/", n=1).str[1]                       # <level>/<status>/<seed>
    E = raw.pivot(index="key", columns="step", values="Euclid_dist")
    P = raw.pivot(index="key", columns="step", values="p_success")
    assert pe["episode"].isin(E.index).all(), "per_episode 의 에피소드가 raw 표에 없다"

    curve, within, md = [], [], [f"# {ds} — 실패 지점 t* 로 정렬한 전이 거리\n"]
    for st, lab in (("failure", "실패 (실제 t*)"), ("success", "성공 (가짜 t*)")):
        g = pe[pe["status"] == st]
        e_list = []
        vals = {t: [] for t in TAU}; pv = {t: [] for t in TAU}
        for key, N, ts in zip(g["episode"], g["N"], g["tstar"]):
            d = E.loc[key]; ts = int(ts)
            others = [d[k] for k in range(2, int(N) + 1) if k != ts]
            if others:
                e_list.append(d[ts] - np.mean(others))
            for t in TAU:
                k = ts + t
                if 2 <= k <= N:
                    vals[t].append(d[k])
                if 1 <= k <= N:
                    pv[t].append(P.at[key, k])
        e = np.array(e_list)
        w = stats.wilcoxon(e)
        o = sm["within"]["failure" if st == "failure" else "success_pseudo"]
        within.append(dict(dataset=ds, group=st, n=len(g), Euclid_e_mean=e.mean(), Euclid_e_median=np.median(e), Euclid_frac_pos=(e > 0).mean(),
                           Euclid_p=w.pvalue, cos_e_mean=o["mean"], cos_e_median=o["median"], cos_frac_pos=o["frac_pos"], cos_p=o["p_two_sided"]))
        a = ac[ac["status"] == st].set_index("tau")
        for t in TAU:
            curve.append(dict(dataset=ds, group=st, tau=t, n=len(vals[t]), Euclid_dist=np.mean(vals[t]) if vals[t] else np.nan,
                              cos_dist=a.at[t, "d_mean"] if t in a.index else np.nan, P=np.mean(pv[t]) if pv[t] else np.nan,
                              P_ref=a.at[t, "P_mean"] if t in a.index else np.nan))
    c, wi = pd.DataFrame(curve), pd.DataFrame(within)
    c.to_csv(OUT / f"{ds}_curve.csv", index=False); wi.to_csv(OUT / f"{ds}_within.csv", index=False)
    f, s = c[c.group == "failure"].set_index("tau"), c[c.group == "success"].set_index("tau")
    md += [f"실패 {sm['n_failure_with_tstar']:,}개 (t* 가 있는 것), 성공 {sm['n_success_pseudo']:,}개 (가짜 t*).  t* 분포 (실패): {sm['tstar_hist_failure']}\n",
           "## τ 별 평균 (τ = 0 이 실패 지점으로 들어온 전이)\n",
           "| τ | 전이 | 실패 n | 실패 P | 실패 Euclid_dist | 실패 cos_dist | 성공 n | 성공 P | 성공 Euclid_dist | 성공 cos_dist |", "|---|---|---|---|---|---|---|---|---|---|"]
    for t in TAU:
        name = "t*−1 → t*" if t == 0 else f"t*{t - 1:+d} → t*{t:+d}".replace("t*+0", "t*")
        b0 = "**" if t == 0 else ""
        md.append(f"| {b0}{t:+d}{b0} | {name} | {int(f.at[t, 'n']):,} | {f.at[t, 'P']:.3f} | {f.at[t, 'Euclid_dist']:.1f} | {f.at[t, 'cos_dist']:.4f} "
                  f"| {int(s.at[t, 'n']):,} | {s.at[t, 'P']:.3f} | {s.at[t, 'Euclid_dist']:.1f} | {s.at[t, 'cos_dist']:.4f} |")
    md += ["\n(P 는 그 전이의 도착 스텝 t*+τ 의 P(success).)\n", "## e = (t* 전이 거리) − (같은 에피소드의 나머지 전이 평균)\n",
           "| 집단 | 거리 | n | e 평균 | e 중앙값 | e > 0 비율 | p (Wilcoxon) |", "|---|---|---|---|---|---|---|"]
    for _, r in wi.iterrows():
        g = "실패 (실제 t*)" if r.group == "failure" else "성공 (가짜 t*)"
        md.append(f"| {g} | Euclid_dist | {r.n:,} | {r.Euclid_e_mean:+.2f} | {r.Euclid_e_median:+.2f} | {r.Euclid_frac_pos:.1%} | {pstr(r.Euclid_p)} |")
        md.append(f"| {g} | cos_dist | {r.n:,} | {r.cos_e_mean:+.4f} | {r.cos_e_median:+.4f} | {r.cos_frac_pos:.1%} | {pstr(r.cos_p)} |")
    (OUT / f"{ds}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), "\n")
