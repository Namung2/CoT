#!/usr/bin/env python
"""step probe 쪽 raw 표: 스텝 안 q% 위치의 값을 한 표로 모은다 (변환·표준화 없음. y 만 아래 식).

입력 (config.paths(model))
    <within_step>/<dataset>/within_step_pos.parquet, within_step.parquet     metric/formation/within_step.py
    <pred_step>/<step probe run>/test_pred.parquet                            predict/probing.py --label step (q% 위치)

출력
    <step_raw>/<dataset>_pos.csv.gz     한 행 = 에피소드 × 스텝 × q%  (q = 5, 10, 15, … 100)
        episode, status(1 성공/0 실패), is_test, T(스텝 수), step("step_k" | "answer"), q, tok(스텝 안 1-based 토큰 번호)
        euclid   ‖x_j − x_{j−1}‖             그 지점 토큰 j 가 추가될 때 움직인 크기
        cos      1 − cos(x_{j−1}, x_j)
        align    cos(x_j − x_{j−1}, x_n − x_1)
        theta    angle(x_j − x_{j−1}, x_{j+1} − x_j), 라디안
        p_step   step probe 의 자기 step 분류기가 그 지점에 낸 확률 P(step), seed 평균
                 step probe 는 q = 5, 10, 30, 50, 70, 90, 95, 100 에만 값이 있다. 다른 q 와 answer 구간, test 에 없는 에피소드는 빈칸
        y        −log P(step).  P 를 [1e-4, 1] 로 자른 뒤 log (formation_prep.py 와 같은 식)
    <step_raw>/<dataset>_step.csv       한 행 = 에피소드 × 스텝
        episode, status, is_test, T, step, n_tok, L, normD, tortuosity, mean_theta, sum_theta      (스텝 하나 안의 토큰 점열에 대한 값)

Usage (레포 루트)
    python analysis/step_probing/raw/raw_tables.py --model qwen3-32b
    python analysis/step_probing/raw/raw_tables.py --model llama3.1-8b --dataset gsm8k
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "config.py").exists())))      # analysis/ (config.py)
from config import DATASETS, add_model_arg, paths  # noqa: E402

EPS = 1e-4


def p_step(P: dict, dataset: str) -> pd.DataFrame:
    """(episode, step, q) → p_step: 자기 step 의 분류기가 낸 값만, seed 평균."""
    d = pd.read_parquet(P["pred_step"] / P["pred_step_run"][dataset] / "test_pred.parquet", columns=["target", "seed", "q", "episode", "segment", "p"])
    d = d[(d.target == d.segment) & (d.segment != "answer")]
    m = d.groupby(["episode", "segment", "q"], as_index=False, observed=True).p.mean()
    return m.rename(columns={"segment": "step", "p": "p_step"}).astype({"episode": str, "step": str})


def main():
    ap = add_model_arg(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--dataset", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    a = ap.parse_args()
    P = paths(a.model); P["step_raw"].mkdir(parents=True, exist_ok=True)
    for ds in a.dataset:
        src = P["within_step"] / ds
        pos = pd.read_parquet(src / "within_step_pos.parquet").astype({"episode": str, "step": str})
        n0 = len(pos)
        pos = pos.merge(p_step(P, ds), on=["episode", "step", "q"], how="left")
        assert len(pos) == n0
        pos["y"] = -np.log(pos["p_step"].clip(EPS, 1))
        pos.to_csv(P["step_raw"] / f"{ds}_pos.csv.gz", index=False)
        st = pd.read_parquet(src / "within_step.parquet")
        st.to_csv(P["step_raw"] / f"{ds}_step.csv", index=False)
        print(f"{ds}: pos 행 {len(pos):,} (p_step 있는 행 {int(pos.p_step.notna().sum()):,}, 에피소드 {pos.episode.nunique():,}), step 행 {len(st):,}", flush=True)


if __name__ == "__main__":
    main()
