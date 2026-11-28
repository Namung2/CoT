#!/usr/bin/env python
"""transition/ 공용 표: 에피소드별 궤적 지표(거리·꺾임각·경로 길이·굴곡도)와 스텝 순서 셔플 baseline 을 한 번 계산해 저장한다.
이후 stats.py · lmm.py · failure_position.py 는 캐시를 직접 읽지 않고 이 파일의 parquet 만 읽는다.

(a) 확실한 것 / 막힌 것
    확실: 인접 스텝 거리(KSC 막대) 와 프로브로 성공·실패가 갈린다. 막힘: 어느 전이·어느 성질(크기/방향/굴곡) 이 다른지 모른다.
(b) 이 표가 답하게 해 주는 질문 (교수님 항목 2·3·4·5 의 입력)
    에피소드 하나의 궤적을 "얼마나 움직였나(L)", "결국 어디로 갔나(D)", "얼마나 돌아갔나(tortuosity)", "얼마나 꺾였나(θ)" 로 요약해
    성공·실패를 직접 비교할 수 있게 한다. 같은 양을 스텝 순서를 섞은 baseline 과도 비교한다 (순서가 만드는 구조 vs 벡터 집합 자체).
(c) 직접 비교 설계
    성공·실패 전부를 같은 정의로 계산해 한 표에 둔다 (status 열). 집단 비교·층화·검정은 여기서 하지 않는다 (stats.py).

입력
    common.load_last_vectors(--cache, --tag) 로 q=100 (구간 마지막 토큰) 벡터 v_1..v_T (fp32). answer 구간은 기본 제외 (--with-answer).
    pad 캐시(gsm8k/gsmplus) 의 빈 스텝은 NaN 벡터이고 항상 뒤쪽에만 있다 → T = 유효 스텝 수 (common.step_mask).
    is_test: --pred (기본 predict/output/<dataset 기본 status run>/test_pred.parquet) 에 있는 에피소드면 1. 키는 4토큰 전체 id.

정의
    v_k            스텝 k 마지막 토큰 벡터 (d=5120), k = 1..T
    norm_k         = ‖v_k‖₂                                          k = 1..T        상태 벡터 크기 (드리프트 확인용, 2026-11-10 추가)
    dv_k           = v_{k+1} − v_k                                   k = 1..T−1      변위
    euclid_k       = ‖dv_k‖₂,   log_euclid_k = log euclid_k
    cos_k          = 1 − cos(v_k, v_{k+1})                           KSC 규약: 두 상태 벡터 사이 코사인 거리
    theta_k        = angle(dv_k, dv_{k+1}) ∈ [0, π]                  k = 1..T−2      연속 변위 사이 꺾임각 (라디안으로 저장)
                     열 이름은 꺾임이 일어난 점 (theta_S2 = S1→S2 와 S2→S3 사이).
    L              = Σ_k euclid_k                                    경로 길이
    D              = v_T − v_1,   normD = ‖D‖                        순변위
    tortuosity     = L / normD  (≥ 1)
    sum_theta      = Σ_k theta_k,   mean_theta = 평균                T < 3 이면 NaN
    align_k        = cos(dv_k, D)                                    각 변위가 총 변위 방향과 얼마나 정렬되는지 (항목 5·방향 분석용)
    bend           = #{k : theta_k > τ_e}                            τ_e = 그 에피소드 자신의 셔플 theta 중앙값 (아래). 상수 임계값 없음.
                     --bend-deg 를 주면 그 각도로 전 에피소드 덮어쓰기 (override, meta.json 에 기록).

baseline (접미사 _shuf, 실측 − 셔플 = _delta)
    common.shuffle_step_order 로 에피소드 안에서 스텝 순서를 섞고 L·normD·tortuosity·sum_theta·mean_theta·bend 를 다시 계산,
    --n-shuffle (기본 20) 회 평균. seed = --seed + 회차. 스텝 순서를 섞어도 벡터 집합은 같으므로 실측 − 셔플 = "순서(궤적) 가 만드는 구조".
    셔플 theta 의 에피소드별 분위수 theta_shuf_p05 … p95 (n_shuffle × (T−2) 개 값에서) 를 함께 저장한다. p50 이 bend 의 τ_e.
    bend_shuf = 셔플마다 #{theta > τ_e} 의 평균.

    셔플 theta 의 기대값 (구현 검증용 — 상수를 분석에 쓰는 게 아니라 셔플이 맞게 됐는지 확인):
        순서를 섞으면 연속 변위 dv_k = v_b − v_a, dv_{k+1} = v_c − v_b 는 꼭짓점 v_b 를 공유한다. v 들이 서로 독립이고 같은 분포(평균 μ, 성분 분산 σ²)면
        E[dv_k·dv_{k+1}] = E[b·c − b·b − a·c + a·b] = μ² − (σ²+μ²) − μ² + μ² = −σ²,   E‖dv‖² = 2σ²
        고차원에서 노름이 집중하므로 E[cos θ] ≈ −σ²/(2σ²) = −1/2 → θ ≈ arccos(−1/2) = 120°.
        (독립 변위라면 90° 지만 여기서는 꼭짓점을 공유해 120° 다.) meta.json 에 데이터셋 전체 셔플 theta 평균과 이 기대값, 2° 안인지 기록.

제외
    T < 2 (변위가 하나도 없음) 인 에피소드는 표에서 빼고 meta.json 에 사유·개수를 남긴다.

산출물 (--out, 기본 metric/transition/output/<dataset>/)   ※ 같은 경로에 table_wide.parquet 가 있으면 --force 없이는 중단
    table_wide.parquet   에피소드 1행.
        episode, status(1 성공/0 실패), is_test, T,
        L, normD, tortuosity, sum_theta, mean_theta, bend, bend_tau (τ_e, 라디안),
        norm_S1..S{S}, euclid_S1..S{S−1}, log_euclid_S1.., cos_S1.., align_S1.., theta_S2..theta_S{S−1}   (S = 구간 수; k ≥ T 인 위치는 NaN)
        L_shuf, L_delta, …, bend_shuf, bend_delta,  theta_shuf_p05, p10, p25, p50, p75, p90, p95
    table_long.parquet   에피소드 × 전이 1행 (k = 1..T−1 만): episode, status, is_test, T, pos(k), euclid, log_euclid, cos, theta(그 전이의 도착점 꺾임; 마지막 전이는 NaN), align
    meta.json            n_success, n_failure, n_test, excluded {사유: 수}, S, Tmax, n_shuffle, seed, with_answer, caches, pred,
                         bend_threshold {mode: shuffle_median | override, deg}, shuffle_theta {mean_deg, analytic_deg, within_2deg},
                         created, elapsed_s, maxrss_gb, columns_wide

Usage (레포 루트, cot_llm313. CPU 만 쓰고 데이터셋당 1분 안쪽 · 메모리 ~6GB. 네 개 동시에 띄워도 된다)
    python metric/transition/table.py --dataset plan      --cache latent/pct_vectors/plan/CustomBabyAI-GoToRedBall-Small-4Dists-v0
    python metric/transition/table.py --dataset decompose --cache latent/pct_vectors/decompose/BabyAI-GoTo-v0
    python metric/transition/table.py --dataset gsmplus   --cache latent/pct_vectors/gsmplus/gsmplus-test
    python metric/transition/table.py --dataset gsm8k     --cache latent/pct_vectors/gsm8k/gsm8k-test latent/pct_vectors/gsm8k/gsm8k-train
    python metric/transition/table.py --dataset plan --cache ... --force                      # 이미 있으면 덮어쓰기
    python metric/transition/table.py --dataset plan --cache ... --bend-deg 90                # bend 임계값 override
    정상 종료 확인: 마지막에 "shuffle theta mean … (analytic 120.0°, within 2°: True)" 가 찍혀야 한다.
    gsm8k/gsmplus 는 스텝 수가 섞여 T dist 에 여러 값, T<2 가 있으면 excluded 에 개수가 찍힌다.
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import (ROOT, TRANSITION_OUTPUT, DATASET_NAME, load_last_vectors,   # noqa: E402
                    strip_answer, step_mask, shuffle_step_order, set_seed, test_episodes)

DEFAULT_PRED = {"plan": "plan_status_notitle_last_token", "decompose": "decompose_status_notitle_last_token",
                "gsm8k": "gsm8k_status_last_token", "gsmplus": "gsmplus_status_last_token"}
SUMMARY = ("L", "normD", "tortuosity", "sum_theta", "mean_theta")      # 셔플 baseline 을 같이 내는 요약 (bend 는 τ_e 결정 뒤 따로)
THETA_Q = (5, 10, 25, 50, 75, 90, 95)                                    # 셔플 theta 분위수 (p50 = bend 의 τ_e)
ANALYTIC_SHUF_COS = -0.5                                                 # 꼭짓점 공유 연속 변위의 E[cos θ] (docstring 유도)


# ---------------------------------------------------------------- 점열 → 지표

def path_metrics(X: np.ndarray, want_positions: bool = True) -> dict:
    """X (n, P, d) float32, 유효 점은 앞쪽에 몰려 있고 나머지는 NaN. 점열 하나당 위 정의의 지표.
    반환: n_points (n,), theta (n, P−2), L/normD/tortuosity/sum_theta/mean_theta (n,); want_positions 면 euclid/log_euclid/cos/align (n, P−1) 도."""
    n, P, d = X.shape
    has = ~np.isnan(X[:, :, 0])                                            # NaN 은 벡터 전체가 NaN 이라 첫 성분으로 충분
    T = has.sum(1)
    dv = X[:, 1:] - X[:, :-1]                                              # (n, P−1, d), 무효 전이는 NaN
    euclid = np.linalg.norm(dv, axis=-1)
    last = np.clip(T - 1, 0, P - 1)
    D = X[np.arange(n), last] - X[:, 0]                                    # (n, d) 순변위
    normD = np.linalg.norm(D, axis=-1)
    L = np.nansum(euclid, axis=1); L[T < 2] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        tort = L / normD
        dot = (dv[:, :-1] * dv[:, 1:]).sum(-1)
        theta = np.arccos(np.clip(dot / (euclid[:, :-1] * euclid[:, 1:]), -1.0, 1.0))   # (n, P−2)
        n_theta = np.isfinite(theta).sum(1)
        sum_theta = np.where(n_theta > 0, np.nansum(theta, axis=1), np.nan)
        mean_theta = np.where(n_theta > 0, sum_theta / n_theta, np.nan)
    out = dict(n_points=T, L=L, normD=normD, tortuosity=tort, sum_theta=sum_theta, mean_theta=mean_theta, theta=theta)
    if want_positions:
        with np.errstate(invalid="ignore", divide="ignore"):
            out["cos"] = 1.0 - (X[:, :-1] * X[:, 1:]).sum(-1) / (np.linalg.norm(X[:, :-1], axis=-1) * np.linalg.norm(X[:, 1:], axis=-1))
            out["align"] = (dv * D[:, None, :]).sum(-1) / (euclid * normD[:, None])
            out["log_euclid"] = np.log(euclid)
        out["euclid"] = euclid
    return out


def shuffle_baseline(X: np.ndarray, n_shuffle: int, seed: int):
    """스텝 순서 셔플 baseline. 반환 (summary 평균 dict[SUMMARY], theta_all (n, n_shuffle·(P−2)) 셔플 theta 전부)."""
    n, P, _ = X.shape
    acc = {k: np.zeros(n) for k in SUMMARY}; cnt = {k: np.zeros(n) for k in SUMMARY}
    theta_all = np.full((n, n_shuffle * (P - 2)), np.nan)
    for s in range(n_shuffle):
        m = path_metrics(shuffle_step_order(X, seed + s), want_positions=False)
        theta_all[:, s * (P - 2): (s + 1) * (P - 2)] = m["theta"]
        for k in SUMMARY:
            v = np.asarray(m[k], float); ok = np.isfinite(v)
            acc[k][ok] += v[ok]; cnt[k][ok] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return {k: acc[k] / cnt[k] for k in SUMMARY}, theta_all


def bend_counts(theta: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """#{k : theta_k > τ} — theta (n, P−2), τ (n,) 에피소드별. 전부 NaN 이면 0."""
    with np.errstate(invalid="ignore"):
        return np.nansum(theta > tau[:, None], axis=1).astype(np.int16)


# ---------------------------------------------------------------- 표 조립

def long_rows(m: dict, eps, status, is_test, T) -> pd.DataFrame:
    """유효 전이 (k < T) 만 행으로. theta 는 전이 k 의 도착점 꺾임 (마지막 전이 NaN)."""
    n = m["euclid"].shape[0]
    ii, kk = np.nonzero(np.isfinite(m["euclid"]))
    theta_full = np.concatenate([m["theta"], np.full((n, 1), np.nan)], axis=1)
    return pd.DataFrame({"episode": np.asarray(eps)[ii], "status": status[ii], "is_test": is_test[ii], "T": T[ii], "pos": kk + 1,
                         "euclid": m["euclid"][ii, kk], "log_euclid": m["log_euclid"][ii, kk], "cos": m["cos"][ii, kk],
                         "theta": theta_full[ii, kk], "align": m["align"][ii, kk]})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=list(DATASET_NAME))
    ap.add_argument("--cache", type=Path, nargs="+", required=True, help="latent/pct_vectors/<task>/<level> (여러 개 가능)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--with-answer", action="store_true")
    ap.add_argument("--n-shuffle", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bend-deg", type=float, default=None, help="bend 임계값 override (도). 기본은 에피소드별 셔플 theta 중앙값")
    ap.add_argument("--pred", type=Path, default=None, help="is_test 기준 test_pred.parquet (기본 predict/output/<dataset 기본 status run>)")
    ap.add_argument("--block", type=int, default=4000, help="셔플을 이 에피소드 수씩 나눠 계산 (메모리)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="기본 metric/transition/output/<dataset>")
    a = ap.parse_args()
    t0 = time.time()
    out = a.out or TRANSITION_OUTPUT / a.dataset
    if (out / "table_wide.parquet").exists() and not a.force:
        raise SystemExit(f"{out}/table_wide.parquet 가 이미 있다 — --force 로 덮어쓴다")
    out.mkdir(parents=True, exist_ok=True)
    set_seed(a.seed)
    pred = a.pred or ROOT / "predict" / "output" / DEFAULT_PRED[a.dataset] / "test_pred.parquet"
    test_set = test_episodes(pred) if pred.exists() else set()
    if not test_set:
        print(f"[warn] {pred} 없음 — is_test 전부 0")

    X, eps, status, seg_names, _ = load_last_vectors(a.cache, a.tag)
    X, seg_names = strip_answer(X, seg_names, a.with_answer)
    X = X.astype(np.float32, copy=False)
    has = step_mask(X); T = has.sum(1)
    assert (has == np.sort(has, 1)[:, ::-1]).all(), "빈 스텝이 뒤쪽이 아닌 에피소드가 있다"
    keep = T >= 2
    excluded = {"T<2": int((~keep).sum())}
    X, eps, status, T = X[keep], [e for e, k in zip(eps, keep) if k], status[keep], T[keep]
    n, S, d = X.shape
    is_test = np.array([1 if e in test_set else 0 for e in eps], np.int8)
    names = [s.replace("Step ", "S") for s in seg_names]
    print(f"{n} episodes (success {int(status.sum())} / failure {int((status == 0).sum())}), S={S}, "
          f"T dist { {int(k): int(v) for k, v in zip(*np.unique(T, return_counts=True))} }, excluded {excluded}, is_test {int(is_test.sum())}")

    m = path_metrics(X)
    norm_v = np.linalg.norm(X, axis=-1)                                    # (n, S) ‖v_k‖, 빈 스텝 NaN
    shuf = {k: np.full(n, np.nan) for k in SUMMARY}
    theta_shuf = np.full((n, a.n_shuffle * (S - 2)), np.nan)
    for b in range(0, n, a.block):
        sb, th = shuffle_baseline(X[b: b + a.block], a.n_shuffle, a.seed)
        theta_shuf[b: b + a.block] = th
        for k in SUMMARY:
            shuf[k][b: b + a.block] = sb[k]
    del X

    # bend: τ_e = 에피소드 자신의 셔플 theta 중앙값 (override 면 상수)
    with np.errstate(invalid="ignore"):
        q = {p: np.nanpercentile(theta_shuf, p, axis=1) for p in THETA_Q}
    if a.bend_deg is not None:
        tau = np.full(n, np.deg2rad(a.bend_deg)); bend_mode = {"mode": "override", "deg": a.bend_deg}
    else:
        tau = q[50]; bend_mode = {"mode": "shuffle_median", "deg": None}
    bend = bend_counts(m["theta"], tau)
    bend_shuf = np.stack([bend_counts(theta_shuf[:, s * (S - 2): (s + 1) * (S - 2)], tau) for s in range(a.n_shuffle)], 1).mean(1)

    wide = {"episode": eps, "status": status, "is_test": is_test, "T": T}
    wide.update({k: m[k] for k in SUMMARY}); wide["bend"] = bend; wide["bend_tau"] = tau
    for k in range(S):
        wide[f"norm_{names[k]}"] = norm_v[:, k]
    for key in ("euclid", "log_euclid", "cos", "align"):
        for k in range(S - 1):
            wide[f"{key}_{names[k]}"] = m[key][:, k]
    for k in range(S - 2):
        wide[f"theta_{names[k + 1]}"] = m["theta"][:, k]
    for k in SUMMARY:
        wide[f"{k}_shuf"] = shuf[k]; wide[f"{k}_delta"] = np.asarray(m[k], float) - shuf[k]
    wide["bend_shuf"] = bend_shuf; wide["bend_delta"] = bend - bend_shuf
    for p in THETA_Q:
        wide[f"theta_shuf_p{p:02d}"] = q[p]
    wide_df = pd.DataFrame(wide)
    long_df = long_rows(m, eps, status, is_test, T)

    shuf_mean = float(np.degrees(np.nanmean(theta_shuf)))
    analytic = float(np.degrees(np.arccos(ANALYTIC_SHUF_COS)))
    wide_df.to_parquet(out / "table_wide.parquet", index=False)
    long_df.to_parquet(out / "table_long.parquet", index=False)
    meta = dict(dataset=a.dataset, n_success=int(status.sum()), n_failure=int((status == 0).sum()), n_test=int(is_test.sum()),
                excluded=excluded, S=S, seg_names=seg_names, Tmax=int(T.max()), n_shuffle=a.n_shuffle, seed=a.seed, with_answer=a.with_answer,
                caches=[str(c) for c in a.cache], tag=a.tag, pred=str(pred) if test_set else None,
                bend_threshold=bend_mode,
                shuffle_theta=dict(mean_deg=round(shuf_mean, 2), analytic_deg=round(analytic, 2), within_2deg=bool(abs(shuf_mean - analytic) < 2),
                                   note="E[cos]=-1/2 for consecutive displacements sharing a vertex (see docstring)"),
                real_theta_mean_deg=round(float(np.degrees(np.nanmean(m["theta"]))), 2),
                created=datetime.now().isoformat(timespec="seconds"), elapsed_s=round(time.time() - t0, 1),
                maxrss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), columns_wide=list(wide_df.columns))
    json.dump(meta, open(out / "meta.json", "w"), indent=1, ensure_ascii=False)
    print(f"shuffle theta mean {shuf_mean:.1f}° (analytic {analytic:.1f}°, within 2°: {meta['shuffle_theta']['within_2deg']})   real {meta['real_theta_mean_deg']}°")
    print(f"bend: {bend_mode}  mean bend {bend.mean():.2f} vs shuf {bend_shuf.mean():.2f}")
    print(f"saved → {out}/  (table_wide {wide_df.shape}, table_long {long_df.shape})  {meta['elapsed_s']}s  maxrss {meta['maxrss_gb']} GB")


if __name__ == "__main__":
    main()
