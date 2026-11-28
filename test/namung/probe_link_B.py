#!/usr/bin/env python
"""모델 B 와 probe 의 연결 (에피소드 단위): 궤적 전체 통계량이 실제 성공을 가르는 방향과, probe 가 성공으로 보는 방향.

모델 B   success ~ L + tortuosity + sum_theta + T     (실제 성공 여부, 성공 1 / 실패 0, 로지스틱; model_AB.R 의 task 별 적합과 같은 식)
probe    Psucc ~ L + tortuosity + sum_theta + T       (선형 회귀; Psucc = 그 에피소드의 probe P(성공))
         Psucc 은 두 가지: 스텝 평균 (모든 스텝의 평균) 과 마지막 스텝.
         세 집단에 따로: 전체 / 성공 에피소드만 / 실패 에피소드만.
         T (스텝 수) 는 범주, plan·decompose 는 T = 5 뿐이라 빠진다. T = 2 는 제외.
두 쪽 모두 같은 test 에피소드 (probe 값이 있는 것) 로 적합한다 — 모델 B 도 여기서는 test 에피소드로 다시 적합해 대상을 맞춘다.
비교는 부호와 z (= β / se). 단위가 달라 (로그 오즈 vs 확률) β 크기는 직접 비교하지 않는다.

입력  analysis/raw/<dataset>_{success,failure}.csv, <dataset>_metrics.csv
출력  analysis/probe_link/link_B.csv

Usage (레포 루트)   python test/namung/probe_link_B.py
"""
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "analysis/raw"
OUT = ROOT / "analysis/probe_link"; OUT.mkdir(parents=True, exist_ok=True)
X = ["L", "tortuosity", "sum_theta"]

rows = []
for ds in ("plan", "decompose", "gsmplus", "gsm8k"):
    d = pd.concat([pd.read_csv(RAW / f"{ds}_{s}.csv") for s in ("success", "failure")])
    last = d[d["step"] == d["T"]].set_index("episode")["p_success"]
    e = d.groupby("episode").agg(P_mean=("p_success", "mean"), status=("status", "first"), T=("T", "first"))
    e["Psucc_mean"], e["Psucc_last"], e["success"] = e["P_mean"], last, e["status"]
    w = pd.read_csv(RAW / f"{ds}_metrics.csv").set_index("episode")[X]
    e = e.join(w); e = e[e["T"] >= 3]
    rhs = " + ".join(X) + (" + C(T)" if e["T"].nunique() > 1 else "")
    def add(model, group, m, n):
        for x in X:
            rows.append(dict(dataset=ds, model=model, group=group, term=x, beta=m.params[x], se=m.bse[x], z=m.params[x] / m.bse[x], p=m.pvalues[x], n=n))
    m = smf.logit(f"success ~ {rhs}", e).fit(disp=0); add("B (actual success)", "all", m, len(e))
    for y in ("Psucc_mean", "Psucc_last"):
        for g, sub in (("all", e), ("success", e[e["status"] == 1]), ("failure", e[e["status"] == 0])):
            r = " + ".join(X) + (" + C(T)" if sub["T"].nunique() > 1 else "")
            m = smf.ols(f"{y} ~ {r}", sub).fit(); add(f"probe {y}", g, m, len(sub))
L = pd.DataFrame(rows); L.to_csv(OUT / "link_B.csv", index=False)
pd.set_option("display.width", 220)
print(L.pivot_table(index=["dataset", "term"], columns=["model", "group"], values="z", sort=False).round(1).to_string())
print(L[L.model.str.startswith("B")].round(5).to_string())
