#!/usr/bin/env python
"""State formation 통계 모델의 y 를 만든다: y = −log P(step).

P(step) = step probe (one-vs-rest 선형 로지스틱) 의 step k 분류기가 에피소드 e, step k, 위치 q% 의 hidden state 를
          "step k" 라고 판별한 확률. 자기 step 의 분류기가 낸 값만 쓴다 (test_pred.parquet 의 target == segment 행).
한 행 = 에피소드 × step × 위치 (5, 10, 30, 50, 70, 90, 95, 100 %).
- probe test 에피소드만 (test_pred.parquet 에 있는 것).
- task 마다 스텝 수 T 하나만: plan, decompose T = 5, gsmplus, gsm8k T = 4.  answer 구간은 뺀다.
- 한 에피소드가 여러 seed 의 test 에 들어 있으면 P(step) 을 seed 평균으로 쓴다.
- P(step) 을 [1e-4, 1] 로 자른 뒤 −log.

입력  predict/output/<run>/test_pred.parquet,  S_F_probing/raw/<모델>/<task>_episode.csv (T)
출력  step_probing/raw/<모델>/formation_y.csv.gz    (task, episode, status, step, q, p, y)        status 1 = 성공, 0 = 실패
      step_probing/raw/<모델>/formation_desc.csv    (task, group, step, q, n, y_mean, y_sd, p_mean)   step × 위치별 평균
      step_probing/raw/<모델>/formation_dist.csv    (task, group, rows, …)                            y 의 분포 요약

Usage (레포 루트)   python analysis/step_probing/statistics_analysis/src/formation_prep.py [모델]      (test/namung/model_formation_prep.py 를 옮긴 것. 경로는 config.py)
"""
from pathlib import Path

import numpy as np
import pandas as pd

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "config.py").exists())))      # analysis/ (config.py)
from config import DATASETS, PRED, ROOT, TSEL, paths_from_argv  # noqa: E402
CFG = paths_from_argv()
OUT = CFG["step_raw"]; OUT.mkdir(parents=True, exist_ok=True)
RUN = {t: (CFG["pred_step_run"][t], TSEL[t]) for t in DATASETS}       # (step probe run, T). run 이름과 T 는 config.py
EPS = 1e-4

A = []
for task, (run, T) in RUN.items():
    d = pd.read_parquet(CFG["pred_step"] / run / "test_pred.parquet", columns=["target", "seed", "q", "episode", "status", "segment", "p"])
    d = d[(d.target == d.segment) & (d.segment != "answer")]                                   # 자기 step 의 분류기가 낸 값만
    e = pd.read_csv(CFG["raw"] / f"{task}_episode.csv", usecols=["episode", "T"])
    d = d.merge(e, on="episode"); d = d[d["T"] == T]
    d["step"] = d.segment.str[5:].astype(int)
    m = d.groupby(["episode", "status", "step", "q"], as_index=False).p.mean()                # seed 평균
    m["y"] = -np.log(m.p.clip(EPS, 1)); m.insert(0, "task", task); A.append(m)
    print(f"[{task}] T = {T}: success {m[m.status == 1].episode.nunique():,}, failure {m[m.status == 0].episode.nunique():,}, rows {len(m):,}")
a = pd.concat(A, ignore_index=True); a["group"] = a.status.map({1: "success", 0: "failure"})
a.drop(columns="group").to_csv(OUT / "formation_y.csv.gz", index=False)

g = a.groupby(["task", "group", "step", "q"], sort=False)
pd.DataFrame({"n": g.y.size(), "y_mean": g.y.mean(), "y_sd": g.y.std(), "p_mean": g.p.mean()}).reset_index().to_csv(OUT / "formation_desc.csv", index=False)

top = -np.log(EPS)
dist = lambda s: pd.Series({"rows": len(s), "pct_p_ge_099": 100 * (s <= -np.log(0.99)).mean(), "pct_p_lt_05": 100 * (s > -np.log(0.5)).mean(), "pct_clipped": 100 * (s >= top - 1e-9).mean(),
                            "mean": s.mean(), "sd": s.std(), "median": s.median(), "q75": s.quantile(0.75), "q95": s.quantile(0.95), "q99": s.quantile(0.99), "max": s.max()})
a.groupby(["task", "group"], sort=False).y.apply(dist).unstack().reset_index().to_csv(OUT / "formation_dist.csv", index=False)
print("saved →", OUT)
