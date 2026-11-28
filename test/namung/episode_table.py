#!/usr/bin/env python
"""에피소드 단위 raw 표 (한 행 = 에피소드): 실제 성공/실패(status) 를 y 로 하는 모델의 입력. probe 를 쓰지 않으므로 전체 에피소드.

입력  metric/transition/output/<dataset>/table_wide.parquet   (table.py)
      <cache root>/latent/pct_vectors/...                      (seg_len 만, raw_table.load_seg_len)
열    episode, status(1 성공/0 실패), is_test, T, L
      len_k          스텝 k 의 토큰 수                          k = 2..Tmax
      Euclid_dist_k  ‖v_k − v_{k−1}‖  (스텝 k 로 들어온 전이)    k = 2..Tmax
      cos_dist_k     1 − cos(v_{k−1}, v_k)                       k = 2..Tmax
      align_k        cos(v_k − v_{k−1}, v_T − v_1)               k = 2..Tmax
      theta_k        스텝 k 에서의 꺾임각 (라디안)               k = 2..Tmax−1
      에피소드의 스텝 수 T 를 넘는 k 는 NaN. 변환·표준화 없음.
출력  analysis/raw/<dataset>_episode.csv

Usage (레포 루트)   python test/namung/episode_table.py --dataset plan decompose gsmplus gsm8k
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from raw_table import ROOT, PRED, load_seg_len  # noqa: E402


def build(dataset: str, cache_root: Path) -> pd.DataFrame:
    w = pd.read_parquet(ROOT / "metric/transition/output" / dataset / "table_wide.parquet")
    out = w[["episode", "status", "is_test", "T", "L"]].copy()
    S = max(int(c.split("_S")[1]) for c in w.columns if c.startswith("euclid_S")) + 1          # 구간 수 (Tmax)
    sl = load_seg_len(cache_root, dataset).pivot(index="episode", columns="step", values="len")
    for k in range(2, S + 1):
        out[f"len_{k}"] = out["episode"].map(sl[k]) if k in sl.columns else float("nan")
    for src, dst in (("euclid", "Euclid_dist"), ("cos", "cos_dist"), ("align", "align")):
        for k in range(2, S + 1):                    # table_wide 의 <x>_S{k−1} = 전이 (k−1 → k)
            out[f"{dst}_{k}"] = w[f"{src}_S{k - 1}"].values
    for k in range(2, S):                            # theta_S{k} = 스텝 k 에서의 꺾임
        out[f"theta_{k}"] = w[f"theta_S{k}"].values
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", default=["plan"], choices=list(PRED))
    ap.add_argument("--cache-root", type=Path, default=Path("/dataset/cot/latent/pct_vectors"))
    ap.add_argument("--out", type=Path, default=ROOT / "analysis/raw")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for ds in a.dataset:
        df = build(ds, a.cache_root)
        df.to_csv(a.out / f"{ds}_episode.csv", index=False)
        print(f"{ds}: episodes {len(df)}, success {int(df['status'].sum())}, failure {int((df['status'] == 0).sum())}, "
              f"len NaN among valid steps {int(sum(df[f'len_{k}'].isna()[df['T'] >= k].sum() for k in range(2, int(df['T'].max()) + 1)))}")


if __name__ == "__main__":
    main()
