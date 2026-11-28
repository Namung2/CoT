#!/usr/bin/env python
"""궤적 지표 전부를 raw 값 그대로 표로 만들고, 성공·실패 차이를 스텝별로 잰다 (L_decomp.py 를 모든 지표로 넓힌 것).

이름 (table.py 의 열 → 여기서 쓰는 이름).  k = 스텝 번호, 전이 지표는 "스텝 k 로 들어온 전이 (k−1 → k)" 에 붙인다.
    euclid_S{k−1} → Euclid_dist_k    ‖v_k − v_{k−1}‖                      k = 2..T
    cos_S{k−1}    → cos_dist_k       1 − cos(v_{k−1}, v_k)                 k = 2..T
    align_S{k−1}  → align_k          cos(v_k − v_{k−1}, v_T − v_1)         k = 2..T
    theta_S{k}    → theta_k          스텝 k 에서의 꺾임각 (라디안)         k = 2..T−1
    norm_S{k}     → norm_k           ‖v_k‖                                 k = 1..T
    (seg_len)     → len_k            스텝 k 의 토큰 수                     k = 2..T
    L             → L                Σ_k Euclid_dist_k
    normD         → straight_dist    ‖v_T − v_1‖
    tortuosity    → tortuosity       L / straight_dist
    mean_theta, sum_theta            theta_k 의 평균, 합
  log_euclid 는 쓰지 않는다. 변환·표준화·보정 없음.

비교  T 층마다 (스텝 수가 다르면 같은 k 가 다른 위치) 지표 × 스텝마다
      n_s, n_f, mean_s, sd_s, mean_f, sd_f, diff = mean_f − mean_s   (raw 값의 평균·표준편차만. 검정·효과 크기 없음)
      실패 에피소드가 50 개 미만인 층은 건너뛴다 (로그에 표시).

입력  analysis/raw/<dataset>_episode.csv (episode_table.py),  metric/transition/output/<dataset>/table_wide.parquet (table.py)
출력  analysis/raw/<dataset>_metrics.csv     에피소드 1 행, 위 이름의 raw 값 전부
      analysis/metric_diff/<dataset>.csv     긴 표 (T, metric, step 행)
      analysis/metric_diff/<dataset>.md      읽기용: 행 = 지표, 열 = 스텝, 칸 = 성공 평균 → 실패 평균 (차이 = 실패 − 성공)

Usage (레포 루트)   python test/namung/metric_diff.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "analysis/raw"
OUT = ROOT / "analysis/metric_diff"; OUT.mkdir(parents=True, exist_ok=True)
STEP = ["Euclid_dist", "cos_dist", "align", "theta", "norm", "len"]
EPI = ["L", "straight_dist", "tortuosity", "mean_theta", "sum_theta"]


def cmp(s, f):
    s, f = s.dropna(), f.dropna()
    return dict(n_s=len(s), n_f=len(f), mean_s=s.mean(), sd_s=s.std(ddof=1), mean_f=f.mean(), sd_f=f.std(ddof=1),
                diff=f.mean() - s.mean())


def fmt(v):
    return f"{v:.4f}" if abs(v) < 10 else f"{v:.1f}"


for ds in ("plan", "decompose", "gsmplus", "gsm8k"):
    e = pd.read_csv(RAW / f"{ds}_episode.csv")
    w = pd.read_parquet(ROOT / "metric/transition/output" / ds / "table_wide.parquet")
    assert (e["episode"].values == w["episode"].values).all()
    Tmax = int(e["T"].max())
    for k in range(1, Tmax + 1):
        e[f"norm_{k}"] = w[f"norm_S{k}"].values
    e["straight_dist"] = w["normD"].values
    for c in ("tortuosity", "mean_theta", "sum_theta"):
        e[c] = w[c].values
    e.to_csv(RAW / f"{ds}_metrics.csv", index=False)

    rows, md = [], [f"# {ds} — 성공 평균 → 실패 평균 (차이 = 실패 − 성공), raw 값\n"]
    for T, g in e.groupby("T"):
        s, f = g[g["status"] == 1], g[g["status"] == 0]
        if len(f) < 50:
            print(f"[{ds} T={T}] 건너뜀: 성공 {len(s)}, 실패 {len(f)}")
            continue
        md += [f"\n## T = {T}   (성공 {len(s):,}, 실패 {len(f):,})\n",
               "| 지표 | " + " | ".join(f"스텝 {k}" for k in range(1, T + 1)) + " |", "|---|" + "---|" * T]
        for m in STEP:
            cells = []
            for k in range(1, T + 1):
                col = f"{m}_{k}"
                if col not in g or g[col].isna().all() or g[col].std() < 1e-9:
                    cells.append("–"); continue
                c = cmp(s[col], f[col]); rows.append(dict(dataset=ds, T=T, metric=m, step=k, **c))
                cells.append(f"{fmt(c['mean_s'])} → {fmt(c['mean_f'])} ({c['diff']:+.3g})")
            md.append(f"| {m} | " + " | ".join(cells) + " |")
        md += ["", "| 에피소드 지표 | 성공 평균 (sd) | 실패 평균 (sd) | 차이 (실패 − 성공) |", "|---|---|---|---|"]
        for m in EPI:
            if g[m].isna().all():
                continue
            c = cmp(s[m], f[m]); rows.append(dict(dataset=ds, T=T, metric=m, step="episode", **c))
            md.append(f"| {m} | {fmt(c['mean_s'])} ({fmt(c['sd_s'])}) | {fmt(c['mean_f'])} ({fmt(c['sd_f'])}) | {c['diff']:+.4g} |")
    pd.DataFrame(rows).to_csv(OUT / f"{ds}.csv", index=False)
    (OUT / f"{ds}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
