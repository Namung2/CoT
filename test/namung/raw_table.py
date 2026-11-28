#!/usr/bin/env python
"""스텝 단위 raw 표: 모델에 넣을 요인과 probe 값을 에피소드 × 스텝 한 행으로 모은다 (변환·표준화 없음).

입력
    metric/transition/output/<dataset>/table_long.parquet, table_wide.parquet   (table.py)
    predict/output/<status run>/test_pred.parquet                                (probing.py --label status, 마지막 토큰)
    <cache root>/latent/pct_vectors/<task>/<level>/<status>/<tag>/chunk_*.pt     (seg_len 만 읽는다)

행  = probe test 에 든 에피소드의 스텝 k (k = 1..T). 전이 요인은 "도착 기준": 스텝 k 행에 전이 (k−1 → k) 의 값을 붙인다.
열
    episode, status(1 성공/0 실패), T, step
    p_success     그 스텝 마지막 토큰의 status probe P(success), seed 평균
    n_seeds       평균에 들어간 seed 수 (에피소드가 test 에 든 횟수)
    judge         p_success > 0.5 이면 1
    Euclid_dist   ‖v_k − v_{k−1}‖              스텝 1 은 NaN (들어오는 전이 없음)
    cos_dist      1 − cos(v_{k−1}, v_k)         스텝 1 은 NaN
    align         cos(v_k − v_{k−1}, v_T − v_1) 스텝 1 은 NaN
    theta         스텝 k 에서의 꺾임각 (라디안) = angle(들어온 전이, 나가는 전이). 스텝 1 과 마지막 스텝은 NaN
    last          마지막 스텝이면 1
    len           스텝 k 의 토큰 수 (seg_len)
    L             에피소드 총 이동거리 Σ Euclid_dist (에피소드 안에서 같은 값)

출력  analysis/raw/<dataset>_success.csv, <dataset>_failure.csv

Usage (레포 루트)
    python test/namung/raw_table.py --dataset plan decompose gsmplus gsm8k
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
PRED = {"plan": "plan_status_notitle_last_token", "decompose": "decompose_status_notitle_last_token",
        "gsm8k": "gsm8k_status_last_token", "gsmplus": "gsmplus_status_last_token"}
CACHE = {"plan": ["plan/CustomBabyAI-GoToRedBall-Small-4Dists-v0"], "decompose": ["decompose/BabyAI-GoTo-v0"],
         "gsmplus": ["gsmplus/gsmplus-test"], "gsm8k": ["gsm8k/gsm8k-test", "gsm8k/gsm8k-train"]}


def load_seg_len(cache_root: Path, dataset: str) -> pd.DataFrame:
    rows = []
    for rel in CACHE[dataset]:
        task, level = rel.split("/")
        for status in ("success", "failure"):
            tags = sorted(p for p in (cache_root / rel / status).iterdir() if p.is_dir())
            if len(tags) != 1:
                raise SystemExit(f"{cache_root / rel / status}: 태그 폴더가 {len(tags)} 개")
            for f in sorted(tags[0].glob("chunk_*.pt")):
                d = torch.load(f, map_location="cpu", weights_only=False)
                names = list(d["seg_names"])
                sl = d["seg_len"].numpy()
                if names[-1] == "answer":
                    sl = sl[:, :-1]
                for s, row in zip(d["seeds"], sl):
                    for k, n in enumerate(row, 1):
                        if n > 0:
                            rows.append((f"{task}/{level}/{status}/{s}", k, int(n)))
    return pd.DataFrame(rows, columns=["episode", "step", "len"])


def build(dataset: str, cache_root: Path, pred_root: Path, by_seed: bool = False) -> pd.DataFrame:
    tdir = ROOT / "metric/transition/output" / dataset
    long = pd.read_parquet(tdir / "table_long.parquet")
    wide = pd.read_parquet(tdir / "table_wide.parquet", columns=["episode", "status", "T", "L"])

    pred = pd.read_parquet(pred_root / PRED[dataset] / "test_pred.parquet")
    pred = pred[(pred["probe"].astype(str) == "status") & pred["target"].astype(str).str.startswith("step_")]
    pred = pred.assign(step=pred["target"].astype(str).str.split("_").str[1].astype(int), episode=pred["episode"].astype(str))
    if by_seed:      # seed 마다 한 행 (평균하지 않음). n_seeds = 그 에피소드가 test 에 든 seed 수
        p = pred[["episode", "step", "seed", "p"]].rename(columns={"p": "p_success"})
        p = p.assign(n_seeds=p.groupby(["episode", "step"])["seed"].transform("size"))
    else:
        p = pred.groupby(["episode", "step"])["p"].agg(p_success="mean", n_seeds="size").reset_index()

    # 스텝 격자: test 에피소드 × k = 1..T
    ep = wide[wide["episode"].isin(set(p["episode"]))]
    grid = ep.loc[ep.index.repeat(ep["T"])].copy()
    grid["step"] = grid.groupby("episode").cumcount() + 1
    out = grid.merge(p, on=["episode", "step"], how="left")

    # 들어오는 전이 (k−1 → k): table_long 의 pos = k−1
    inc = long[["episode", "pos", "euclid", "cos", "align"]].rename(
        columns={"euclid": "Euclid_dist", "cos": "cos_dist"}).assign(step=lambda d: d["pos"] + 1).drop(columns="pos")
    out = out.merge(inc, on=["episode", "step"], how="left")
    # 스텝 k 의 꺾임각: table_long 에서 pos = k−1 행의 theta (그 전이의 도착점 = 스텝 k)
    th = long[["episode", "pos", "theta"]].assign(step=lambda d: d["pos"] + 1).drop(columns="pos")
    out = out.merge(th, on=["episode", "step"], how="left")

    out["last"] = (out["step"] == out["T"]).astype(int)
    out = out.merge(load_seg_len(cache_root, dataset), on=["episode", "step"], how="left")
    out["judge"] = (out["p_success"] > 0.5).astype("Int64").where(out["p_success"].notna())
    sd = ["seed"] if by_seed else []
    cols = ["episode", "status", "T", "step"] + sd + ["p_success", "n_seeds", "judge",
            "Euclid_dist", "cos_dist", "align", "theta", "last", "len", "L"]
    return out[cols].sort_values(["episode", "step"] + sd).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", default=["plan"], choices=list(PRED))
    ap.add_argument("--cache-root", type=Path, default=Path("/dataset/cot/latent/pct_vectors"))
    ap.add_argument("--pred-root", type=Path, default=Path("/dataset/cot/predict/output"))
    ap.add_argument("--out", type=Path, default=ROOT / "analysis/raw")
    ap.add_argument("--by-seed", action="store_true",
                    help="seed 평균 대신 seed 마다 한 행 (seed 열 추가) → <dataset>_<status>_byseed.csv")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    suf = "_byseed" if a.by_seed else ""
    for ds in a.dataset:
        df = build(ds, a.cache_root, a.pred_root, a.by_seed)
        for name, st in (("success", 1), ("failure", 0)):
            sub = df[df["status"] == st]
            sub.to_csv(a.out / f"{ds}_{name}{suf}.csv", index=False)
            print(f"{ds} {name}: episodes {sub['episode'].nunique()}, rows {len(sub)}, "
                  f"NaN p {int(sub['p_success'].isna().sum())}, NaN len {int(sub['len'].isna().sum())}")


if __name__ == "__main__":
    main()
