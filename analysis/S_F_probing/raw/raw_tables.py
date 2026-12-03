#!/usr/bin/env python
"""통계 모델의 입력이 되는 raw 표 네 가지를 만든다 (변환·표준화 없음).
test/namung/raw_table.py, episode_table.py, metric_diff.py 를 한 파일로 옮긴 것이다. 열의 정의와 계산은 그대로다.

입력 (config.paths(model))
    <transition>/<dataset>/table_long.parquet, table_wide.parquet        metric/transition/table.py
    <pred>/<status run>/test_pred.parquet                                predict/probing.py --label status (마지막 토큰)
    <cache>/<task>/<level>/<status>/<tag>/chunk_*.pt                     inference/pct_cache.py (seg_len 만 읽는다)

출력
    steps    <raw>/<dataset>_success.csv, <dataset>_failure.csv     한 행 = probe test 에 든 에피소드의 스텝 k (k = 1..T)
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
             --by-seed 면 seed 평균 대신 seed 마다 한 행 (seed 열 추가) → <dataset>_<status>_byseed.csv
    episode  <raw>/<dataset>_episode.csv                             한 행 = 에피소드 (probe 를 쓰지 않으므로 전체 에피소드)
                 episode, status, is_test, T, L
                 len_k, Euclid_dist_k, cos_dist_k, align_k (k = 2..Tmax), theta_k (k = 2..Tmax−1). T 를 넘는 k 는 NaN
    metrics  <raw>/<dataset>_metrics.csv                             episode 표 + norm_k (k = 1..Tmax), straight_dist, tortuosity, mean_theta, sum_theta
                 norm_k = ‖v_k‖,  straight_dist = ‖v_T − v_1‖,  tortuosity = L / straight_dist
    diff     <raw>/metric_diff/<dataset>.csv, <dataset>.md           T 층마다 지표 × 스텝마다 성공·실패의 raw 평균과 표준편차
                 n_s, n_f, mean_s, sd_s, mean_f, sd_f, diff = mean_f − mean_s  (검정·효과 크기 없음)
                 실패 에피소드가 50 개 미만인 층은 건너뛴다 (로그에 표시)

Usage (레포 루트)
    python analysis/S_F_probing/raw/raw_tables.py --model llama3.1-8b                          # 네 데이터셋, 네 표 전부
    python analysis/S_F_probing/raw/raw_tables.py --model qwen3-32b --dataset plan --tables steps episode
    python analysis/S_F_probing/raw/raw_tables.py --model qwen3-32b --tables steps --by-seed
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import pandas as pd
import torch

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "config.py").exists())))      # analysis/ (config.py)
from config import CACHE, DATASETS, PRED, add_model_arg, paths

STEP = ["Euclid_dist", "cos_dist", "align", "theta", "norm", "len"]
EPI = ["L", "straight_dist", "tortuosity", "mean_theta", "sum_theta"]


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


def build_steps(dataset: str, P: dict, seg_len: pd.DataFrame, by_seed: bool = False) -> pd.DataFrame:
    tdir = P["transition"] / dataset
    long = pd.read_parquet(tdir / "table_long.parquet")
    wide = pd.read_parquet(tdir / "table_wide.parquet", columns=["episode", "status", "T", "L"])

    pred = pd.read_parquet(P["pred"] / PRED[dataset] / "test_pred.parquet")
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
    out = out.merge(seg_len, on=["episode", "step"], how="left")
    out["judge"] = (out["p_success"] > 0.5).astype("Int64").where(out["p_success"].notna())
    sd = ["seed"] if by_seed else []
    cols = ["episode", "status", "T", "step"] + sd + ["p_success", "n_seeds", "judge",
            "Euclid_dist", "cos_dist", "align", "theta", "last", "len", "L"]
    return out[cols].sort_values(["episode", "step"] + sd).reset_index(drop=True)


def build_episode(dataset: str, P: dict, seg_len: pd.DataFrame) -> pd.DataFrame:
    w = pd.read_parquet(P["transition"] / dataset / "table_wide.parquet")
    out = w[["episode", "status", "is_test", "T", "L"]].copy()
    S = max(int(c.split("_S")[1]) for c in w.columns if c.startswith("euclid_S")) + 1          # 구간 수 (Tmax)
    sl = seg_len.pivot(index="episode", columns="step", values="len")
    for k in range(2, S + 1):
        out[f"len_{k}"] = out["episode"].map(sl[k]) if k in sl.columns else float("nan")
    for src, dst in (("euclid", "Euclid_dist"), ("cos", "cos_dist"), ("align", "align")):
        for k in range(2, S + 1):                    # table_wide 의 <x>_S{k−1} = 전이 (k−1 → k)
            out[f"{dst}_{k}"] = w[f"{src}_S{k - 1}"].values
    for k in range(2, S):                            # theta_S{k} = 스텝 k 에서의 꺾임
        out[f"theta_{k}"] = w[f"theta_S{k}"].values
    return out


def build_metrics(dataset: str, P: dict, e: pd.DataFrame) -> pd.DataFrame:
    """episode 표 e 에 norm_k, straight_dist, tortuosity, mean_theta, sum_theta 를 붙인다."""
    e = e.copy()
    w = pd.read_parquet(P["transition"] / dataset / "table_wide.parquet")
    assert (e["episode"].values == w["episode"].values).all()
    Tmax = int(e["T"].max())
    for k in range(1, Tmax + 1):
        e[f"norm_{k}"] = w[f"norm_S{k}"].values
    e["straight_dist"] = w["normD"].values
    for c in ("tortuosity", "mean_theta", "sum_theta"):
        e[c] = w[c].values
    return e


def cmp(s, f):
    s, f = s.dropna(), f.dropna()
    return dict(n_s=len(s), n_f=len(f), mean_s=s.mean(), sd_s=s.std(ddof=1), mean_f=f.mean(), sd_f=f.std(ddof=1),
                diff=f.mean() - s.mean())


def fmt(v):
    return f"{v:.4f}" if abs(v) < 10 else f"{v:.1f}"


def build_diff(ds: str, e: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """metrics 표 e → (긴 표, 읽기용 md)."""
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
    return pd.DataFrame(rows), "\n".join(md) + "\n"


def main():
    ap = add_model_arg(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--dataset", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--tables", nargs="+", default=["steps", "episode", "metrics"], choices=["steps", "episode", "metrics", "diff"])
    ap.add_argument("--by-seed", action="store_true", help="steps: seed 평균 대신 seed 마다 한 행 → <dataset>_<status>_byseed.csv")
    a = ap.parse_args()
    P = paths(a.model)
    P["raw"].mkdir(parents=True, exist_ok=True)
    for ds in a.dataset:
        seg_len = load_seg_len(P["cache"], ds)
        if "steps" in a.tables:
            df, suf = build_steps(ds, P, seg_len, a.by_seed), "_byseed" if a.by_seed else ""
            for name, st in (("success", 1), ("failure", 0)):
                sub = df[df["status"] == st]
                sub.to_csv(P["raw"] / f"{ds}_{name}{suf}.csv", index=False)
                print(f"{ds} {name}: episodes {sub['episode'].nunique()}, rows {len(sub)}, "
                      f"NaN p {int(sub['p_success'].isna().sum())}, NaN len {int(sub['len'].isna().sum())}")
        if not {"episode", "metrics", "diff"} & set(a.tables):
            continue
        e = build_episode(ds, P, seg_len)
        if "episode" in a.tables:
            e.to_csv(P["raw"] / f"{ds}_episode.csv", index=False)
            print(f"{ds}: episodes {len(e)}, success {int(e['status'].sum())}, failure {int((e['status'] == 0).sum())}, "
                  f"len NaN among valid steps {int(sum(e[f'len_{k}'].isna()[e['T'] >= k].sum() for k in range(2, int(e['T'].max()) + 1)))}")
        if not {"metrics", "diff"} & set(a.tables):
            continue
        m = build_metrics(ds, P, e)
        if "metrics" in a.tables:
            m.to_csv(P["raw"] / f"{ds}_metrics.csv", index=False)
        if "diff" in a.tables:
            out = P["raw"] / "metric_diff"; out.mkdir(parents=True, exist_ok=True)
            # metric_diff.py 와 같은 값이 나오게: episode 표의 열은 csv 로 저장한 값 (float64), 붙이는 열은 parquet 의 값 (float32) 으로 평균을 낸다
            rows, md = build_diff(ds, build_metrics(ds, P, pd.read_csv(io.StringIO(e.to_csv(index=False)))))
            rows.to_csv(out / f"{ds}.csv", index=False)
            (out / f"{ds}.md").write_text(md)
            print(md)


if __name__ == "__main__":
    main()
