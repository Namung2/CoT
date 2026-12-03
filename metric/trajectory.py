"""점열(벡터의 순서 있는 나열) 하나에 대한 궤적 지표. transition 과 formation 이 같이 쓴다.

    metric/transition/table.py        점열 = 스텝 마지막 토큰 v_1..v_T          (스텝 사이)
    metric/formation/within_step.py   점열 = 스텝 하나 안의 토큰 x_1..x_n       (스텝 안)

정의 (점열 p_1..p_P)
    dv_k        = p_{k+1} − p_k                                   변위
    euclid_k    = ‖dv_k‖₂,   log_euclid_k = log euclid_k
    cos_k       = 1 − cos(p_k, p_{k+1})                           두 점 벡터 사이 코사인 거리
    theta_k     = angle(dv_k, dv_{k+1}) ∈ [0, π]                  연속 변위 사이 꺾임각 (라디안)
    L           = Σ_k euclid_k                                    경로 길이
    D           = p_P − p_1,   normD = ‖D‖                        순변위
    tortuosity  = L / normD  (≥ 1)
    sum_theta   = Σ_k theta_k,   mean_theta = 평균                점이 3개 미만이면 NaN
    align_k     = cos(dv_k, D)                                    각 변위가 순변위 방향과 얼마나 정렬되는지
"""
from __future__ import annotations

import numpy as np

# test 에피소드를 정하는 기준 status probe run (predict/output/<run>/test_pred.parquet)
DEFAULT_PRED = {"plan": "plan_status_notitle_last_token", "decompose": "decompose_status_notitle_last_token",
                "gsm8k": "gsm8k_status_last_token", "gsmplus": "gsmplus_status_last_token"}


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
