#!/usr/bin/env python
"""실패 지점 t* 로 정렬 (KSC distance_test.py 방식) 을 Euclid_dist 말고 다른 지표에 적용한다. 스텝 수 N 마다 따로.

    t*   = 에피소드 안에서 probe P(success) 가 가장 크게 떨어진 스텝. distance_test.py (KSC 제출본, 수정하지 않음) 가 정한 값을 그대로 읽는다.
           성공 에피소드에는 실패 지점이 없으므로 스텝 수가 같은 실패 에피소드의 t* 분포에서 뽑은 가짜 t* (per_episode.csv 의 pseudo = True).
    τ    = k − t*  (k = 그 값이 붙는 위치)
    e    = (τ = 0 의 값) − (같은 에피소드의 나머지 위치 값의 평균).  e > 0 이면 실패 지점에서 그 지표가 더 크다.
    p    = e 에 대한 Wilcoxon signed-rank 양측 (보정 없음)
지표와 위치 k
    cos_dist  1 − cos(v_{k−1}, v_k)             전이 k−1→k (k = 2..N).   τ = 0 : t* 로 들어온 전이
    align     cos(v_k − v_{k−1}, v_N − v_1)     전이 k−1→k (k = 2..N).   τ = 0 : t* 로 들어온 전이
    theta     스텝 k 에서의 꺾임각 (라디안)      스텝 k (k = 2..N−1).     τ = 0 : 스텝 t* 에서의 꺾임 (t* = N 이면 없음)
    norm      ‖v_k‖                             스텝 k (k = 1..N).       τ = 0 : 스텝 t*
    len       |s_k| 토큰 수                      스텝 k (k = 2..N).       τ = 0 : 스텝 t*
실패 에피소드 (t* 가 있는 것) 가 50 개 미만인 층은 뺀다.

입력  /dataset/cot/metric/pointwise/output/distance_test/<dataset>/per_episode.csv,  S_F_probing/raw/<모델>/<dataset>_metrics.csv
출력  S_F_probing/statistics_analysis/tstar_drop/<모델>/tstar_align/metrics_within.csv (층 × 지표 × 집단의 e 요약),  metrics_curve.csv (τ 별 n, 평균, 표준편차)

Usage (레포 루트)   python analysis/S_F_probing/statistics_analysis/tstar_drop/src/tstar_align_metrics.py [모델]      (test/namung/tstar_align_metrics.py 를 옮긴 것. 경로는 config.py)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "config.py").exists())))      # analysis/ (config.py)
from config import PRED, ROOT, paths_from_argv  # noqa: E402
CFG = paths_from_argv()
SRC = CFG["distance_test"]
OUT = CFG["tstar"] / "tstar_align"
MET = {"cos_dist": (2, 0), "align": (2, 0), "theta": (2, 1), "norm": (1, 0), "len": (2, 0)}     # 지표: (첫 위치 k0, 끝에서 빼는 수)

W, C = [], []
for ds in ("plan", "decompose", "gsmplus", "gsm8k"):
    pe = pd.read_csv(SRC / ds / "per_episode.csv")
    m = pd.read_csv(CFG["raw"] / f"{ds}_metrics.csv"); m["key"] = m["episode"].str.split("/", n=1).str[1]; m = m.set_index("key")
    for N, gN in pe.groupby("N"):
        if (gN["status"] == "failure").sum() < 50:
            continue
        for met, (k0, end) in MET.items():
            ks = list(range(k0, N - end + 1))
            for st in ("failure", "success"):
                g = gN[gN["status"] == st]
                V = m.loc[g["episode"], [f"{met}_{k}" for k in ks]].to_numpy(float); ts = g["tstar"].to_numpy(int)
                e, cur = [], {}
                for row, t in zip(V, ts):
                    for k, v in zip(ks, row):
                        cur.setdefault(k - t, []).append(v)
                    if t in ks:
                        oth = [v for k, v in zip(ks, row) if k != t]
                        if oth:
                            e.append(row[ks.index(t)] - np.mean(oth))
                e = np.array(e)
                W.append(dict(dataset=ds, N=N, metric=met, group=st, n_episode=len(g), n_e=len(e), e_mean=e.mean(), e_median=np.median(e),
                              frac_pos=(e > 0).mean(), p=stats.wilcoxon(e).pvalue))
                C += [dict(dataset=ds, N=N, metric=met, group=st, tau=t, n=int(np.sum(~np.isnan(v))), mean=np.nanmean(v), sd=np.nanstd(v, ddof=1) if np.sum(~np.isnan(v)) > 1 else np.nan) for t, v in sorted(cur.items())]
W, C = pd.DataFrame(W), pd.DataFrame(C)
W.to_csv(OUT / "metrics_within.csv", index=False); C.to_csv(OUT / "metrics_curve.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
print(W.to_string(index=False))
