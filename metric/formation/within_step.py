#!/usr/bin/env python
"""state formation: 스텝 하나 안에서 토큰이 하나씩 추가될 때 hidden state 가 어떻게 움직이는지 잰다.

점열 지표의 정의는 metric/trajectory.py 에 있고 (transition/table.py 와 같이 쓴다), 여기서는 점열을
"스텝 하나에 속한 토큰 x_1..x_n" 으로 잡는다. 스텝 사이의 이동은 다루지 않는다 (그건 metric/transition/).

입력
    <hidden-root>/<task>/<level>/<status>/chunk_XXXX.pt      (inference/extract.py 출력, 읽기만 한다)
    구간은 extract.gen_view 기준 [Step 1]...[Step N][answer]. 프롬프트는 뺀다. answer 구간도 행으로 남긴다 (step = "answer").
    --subset test (기본): predict/output/<기준 status run>/test_pred.parquet 에 있는 에피소드만.  --subset all: 전부.

지표 (스텝 하나의 토큰 벡터 x_1..x_n, 마지막 레이어, fp32. 식은 trajectory.py)
    토큰마다 나오는 값 — 토큰 j (2 ≤ j ≤ n) 에 붙인다
        euclid_j  = ‖x_j − x_{j−1}‖₂                               토큰 j 가 추가될 때 움직인 크기
        cos_j     = 1 − cos(x_{j−1}, x_j)
        align_j   = cos(x_j − x_{j−1}, x_n − x_1)                  그 이동이 스텝 전체 순변위 방향과 정렬된 정도
        theta_j   = angle(x_j − x_{j−1}, x_{j+1} − x_j)            토큰 j 에서 꺾인 각, 라디안 (j ≤ n − 1)
    스텝 하나에 값 하나
        n_tok, L, normD, tortuosity, mean_theta, sum_theta

스텝 안 위치
    q ∈ {5, 10, 15, …, 100} 마다 그 지점의 토큰 하나 j = ⌈q·n/100⌉ 의 값을 그대로 쓴다 (구간 평균을 내지 않는다).
    inference/pct_cache.py 의 q% 지점과 같은 규칙이다. q = 100 이 스텝 마지막 토큰.
    j = 1 인 지점은 앞 토큰이 없어 euclid, cos, align 이 없고, j = n 인 지점은 뒤 토큰이 없어 theta 가 없다 (NaN).
    짧은 스텝에서는 서로 다른 q 가 같은 토큰을 가리킬 수 있다 — 어느 토큰인지 tok 열에 남긴다.

산출물 (--out, 기본 metric/formation/output/<dataset>/)
    within_step_pos.parquet    episode, status(1 성공 / 0 실패), is_test, T(스텝 수), step("step_k" | "answer"), q, tok(스텝 안 1-based 토큰 번호),
                               euclid, cos, align, theta
    within_step.parquet        episode, status, is_test, T, step, n_tok, L, normD, tortuosity, mean_theta, sum_theta
    within_step_pos_mean.csv   step × q × status 별 지표마다 n(값이 있는 에피소드 수), mean, q25, q50, q75   (원값 요약. 검정은 하지 않는다)
    within_step_mean.csv       step × status 별 n, 지표 평균

Usage (레포 루트, cot 환경. CPU)
    python metric/formation/within_step.py --dataset gsm8k
    python metric/formation/within_step.py --dataset plan --workers 3          # plan, decompose 는 청크가 3–5GB
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "metric"))
sys.path.insert(0, str(ROOT / "inference"))
from common import STATUSES, test_episodes            # noqa: E402
from trajectory import DEFAULT_PRED, path_metrics     # noqa: E402
from extract import gen_view                          # noqa: E402

HIDDEN_ROOT = Path("/dataset/cot/latent/hidden_states")
LEVELS = {"plan": ["CustomBabyAI-GoToRedBall-Small-4Dists-v0"], "decompose": ["BabyAI-GoTo-v0"],
          "gsmplus": ["gsmplus-test"], "gsm8k": ["gsm8k-test", "gsm8k-train"]}
Q_GRID = np.arange(5, 101, 5)
POS = ("euclid", "cos", "align", "theta")                                  # 토큰마다 나오는 값
SUMMARY = ("n_tok", "L", "normD", "tortuosity", "mean_theta", "sum_theta")  # 스텝 하나에 값 하나


def step_metrics(x: np.ndarray) -> tuple[dict, list[dict]]:
    """x (n, d) fp32: 스텝 하나의 토큰 벡터 → (스텝 요약, 위치 지점별 행)."""
    n = len(x)
    if n < 2:
        return dict(n_tok=n, **{k: np.nan for k in SUMMARY[1:]}), []
    m = path_metrics(x[None])
    summary = dict(n_tok=n, **{k: float(m[k][0]) for k in SUMMARY[1:]})
    val = {k: np.concatenate([[np.nan], m[k][0]]) for k in ("euclid", "cos", "align")}   # (n,)  토큰 j = 1..n, j = 1 은 없음
    val["theta"] = np.concatenate([[np.nan], m["theta"][0], [np.nan]])                   # 꺾인 토큰 j = 2..n−1
    tok = np.ceil(Q_GRID * n / 100.0).astype(int)                                        # 1-based, pct_cache 와 같은 규칙
    pos = [dict(q=int(q), tok=int(j), **{name: float(val[name][j - 1]) for name in POS}) for q, j in zip(Q_GRID, tok)]
    return summary, pos


def one_chunk(job):
    path, task, level, status, keep = job
    d = torch.load(path, map_location="cpu", weights_only=False)
    steps, poss = [], []
    for seed, ep in d["episodes"].items():
        eid = f"{task}/{level}/{status}/{seed}"
        if keep is not None and eid not in keep:
            continue
        E_gen, seg = gen_view(ep)
        n_seg = len(seg) - 1
        for t in range(n_seg):
            key = dict(episode=eid, status=int(status == "success"), T=n_seg - 1,
                       step="answer" if t == n_seg - 1 else f"step_{t + 1}")
            summary, pos = step_metrics(E_gen[seg[t]:seg[t + 1]].float().numpy())
            steps.append({**key, **summary})
            poss += [{**key, **r} for r in pos]
    return steps, poss


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=list(LEVELS))
    ap.add_argument("--hidden-root", type=Path, default=HIDDEN_ROOT)
    ap.add_argument("--subset", choices=("test", "all"), default="test")
    ap.add_argument("--pred", type=Path, default=None, help="test 에피소드를 정하는 test_pred.parquet (기본: trajectory.DEFAULT_PRED)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-chunks", type=int, default=None, help="점검용: status 폴더마다 앞 n 개 청크만")
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = a.out or ROOT / "metric" / "formation" / "output" / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    pred = a.pred or ROOT / "predict" / "output" / DEFAULT_PRED[a.dataset] / "test_pred.parquet"
    tests = test_episodes(pred)
    keep = tests if a.subset == "test" else None

    jobs = []
    for level in LEVELS[a.dataset]:
        for status in STATUSES:
            chunks = sorted((a.hidden_root / a.dataset / level / status).glob("chunk_*.pt"))
            jobs += [(c, a.dataset, level, status, keep) for c in chunks[:a.limit_chunks]]
    print(f"[{a.dataset}] chunks={len(jobs)} subset={a.subset} test_episodes={len(tests)} workers={a.workers}", flush=True)
    t0, steps, poss = time.time(), [], []
    with Pool(a.workers) as pool:
        for i, (s, p) in enumerate(pool.imap_unordered(one_chunk, jobs), 1):
            steps += s; poss += p
            if i % 20 == 0 or i == len(jobs):
                print(f"[{a.dataset}] {i}/{len(jobs)} chunks, steps={len(steps)}, {time.time() - t0:.0f}s", flush=True)

    df, dp = pd.DataFrame(steps), pd.DataFrame(poss)
    for x in (df, dp):
        x.insert(2, "is_test", x["episode"].isin(tests).astype(int))
    df.to_parquet(out / "within_step.parquet", index=False)
    dp.to_parquet(out / "within_step_pos.parquet", index=False)
    g = df.groupby(["step", "status"])
    mean = g[list(SUMMARY)].mean(); mean.insert(0, "n", g.size())
    mean.reset_index().to_csv(out / "within_step_mean.csv", index=False)
    gp = dp.groupby(["step", "q", "status"])[list(POS)]
    stats = {"n": gp.count(), "mean": gp.mean(), "q25": gp.quantile(0.25), "q50": gp.quantile(0.5), "q75": gp.quantile(0.75)}
    pmean = pd.concat({k: v for k, v in stats.items()}, axis=1).swaplevel(axis=1).sort_index(axis=1)
    pmean.columns = [f"{m_}_{k}" for m_, k in pmean.columns]
    pmean.reset_index().to_csv(out / "within_step_pos_mean.csv", index=False)
    if a.subset == "test":
        print(f"[{a.dataset}] test 에피소드 중 hidden state 에 없는 것: {len(tests - set(df['episode']))}")
    print(f"[{a.dataset}] episodes={df['episode'].nunique()} steps={len(df)} pos_rows={len(dp)} -> {out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
