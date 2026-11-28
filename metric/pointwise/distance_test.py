#!/usr/bin/env python
"""KSC 2026 제출본. 로직 수정 금지.

state transition 검정 두 가지: (i) between — 전이별 success vs failure, (ii) within — 급락 지점 t* 의 전이 vs 같은 에피소드의 나머지.

보려는 것: 실패가 state transition 에서 드러난다면 failure 의 인접 step 거리가 success 보다 큰 전이가 있어야 하고 (i),
failure 에피소드 안에서 status probe 의 P(success) 가 무너지는 step t* 의 전이가 다른 전이보다 커야 한다 (ii).
t* 는 에피소드마다 다르므로 (ii) 는 t* 로 정렬해서 본다.

입력
    --cache  latent/pct_vectors/<task>/<level> 캐시에서 직접 계산 (기본 경로. 2026-11-09 metric/pointwise/output/pct_dist 삭제 후 전 데이터셋 이 방식)
    --pairs  옛 pct_distance.py 의 pairs.npz (스크립트·산출물 모두 2026-11-09 삭제, 옵션만 남음)  (cos (n_ep,K,K), row_seg, row_pct, seeds, status, seg_len, seg_names) — 있으면 대신 쓸 수 있다
    --pred   predict/probing.py --label status 의 test_pred.parquet (probe,target,seed,q,episode,status,segment,y,p)
             episode = "<task>/<level>/<status>/<seed>". seed 여러 개의 test 합집합이라 (episode,target) 로 p 를 평균한다.
    두 파일을 "<level>/<status>/<seed>" 로 join (gsm8k 는 test/train 의 seed 가 겹쳐 level 이 필요하다).
    pairs 에 있어도 test 에 한 번도 안 들어간 에피소드는 빠진다.
    → 모집단은 probing test 에 든 에피소드. distance_bar.py 도 같은 모집단·같은 mwu 를 쓴다.

정의 (step 구간만, answer 구간은 형식이 달라 거리가 1 근처라 제외)
    d_t   = cos 거리 (step t−1 마지막 토큰, step t 마지막 토큰), q=100.            t = 2..N
    P_t   = step t 마지막 토큰의 P(success), seed 평균.                               t = 1..N
    t*    = argmin_t (P_t − P_{t−1}), P 가 가장 크게 떨어진 step. 떨어지는 step 이 없으면 제외.
    e_i   = failure 에피소드 i 의 d_{t*} − 나머지 전이의 d 평균                      (에피소드 안 비교)
    success 대조군: failure 의 t* 분포(step 수 N 이 같은 것끼리)에서 가짜 t* 를 뽑아 같은 e 를 만든다.

검정 (유의 = p_two_sided < 0.05 이면서 |rank_biserial| ≥ 0.1)
    (i)  between  전이마다 failure vs success 의 d_t Mann–Whitney U (t* 와 무관, 절대 step 기준).
                  효과 = AUC(F>S), rank_biserial r = 2·AUC − 1 (> 0: failure 가 멀다), Cohen's d.
    (ii) within   failure 의 e_i 에 Wilcoxon signed-rank. 효과 = median e, P(e>0), rank_biserial r = (W⁺ − W⁻)/(W⁺ + W⁻).
                  success 가짜 t* 의 e 에도 같은 검정 (대조: 효과가 없어야 정상).
    p 는 단측 (H1: failure 가 크다 / e > 0), p_two_sided 는 양측.

출력 <out>/
    summary.json         n, t* 분포, t* 에서의 P 낙폭, between (전이별), within (failure / success_pseudo)
    per_episode.csv      에피소드별 episode(level/status/seed), status, seed, N, tstar, pseudo, d_at (d_{t*}), d_base (나머지 평균), e, P_tstar, P_prev
    aligned_curve.csv    τ = t − t* 별 평균 d (failure / success 가짜 t*), 95% CI, n, 같은 τ 의 P 평균
    matrices.npz         절대 step 평균 행렬 (abs_success/abs_failure), t* 정렬 평균 행렬 (aligned_*), tau, steps
    (그림은 안 그린다. 논문 그림은 metric/pointwise/distance_bar.py 가 이 검정의 mwu 로 그린다.)

Usage:
    python metric/pointwise/distance_test.py \\
        --cache latent/pct_vectors/plan/CustomBabyAI-GoToRedBall-Small-4Dists-v0 \\
        --pred predict/output/plan_status_notitle_last_token/test_pred.parquet \\
        --out metric/pointwise/output/distance_test/plan
    python metric/pointwise/distance_test.py --cache latent/pct_vectors/gsmplus/gsmplus-test \\
        --pred predict/output/gsmplus_status_last_token/test_pred.parquet --out metric/pointwise/output/distance_test/gsmplus
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import SIG_P, SIG_R, cohen_d, mwu, load_pred   # noqa: E402
from common import load_cache_matrix as load_cache        # noqa: E402

TAU = np.arange(-3, 3)          # 정렬 창: τ = -3 .. +2 (t* 는 τ=0)


# ------------------------------------------------------------------ 로딩

def load_pairs(path: Path):
    """에피소드별 step×step(q=100) cos 거리 행렬. answer 는 뺀다. 반환 M (n_ep, S, S), N (n_ep,) 유효 step 수, key "level/status/seed".
    level 은 pairs.npz 경로 (metric/pointwise/output/pct_dist/<task>/<level>/<tag>/pairs.npz) 에서 읽는다."""
    z = np.load(path, allow_pickle=True)
    level = Path(path).resolve().parents[1].name
    seg_names = [str(s) for s in z["seg_names"]]
    steps = [s for s in seg_names if s != "answer"]
    rows = [int(np.where((z["row_seg"] == s) & (z["row_pct"] == 100))[0][0]) for s in steps]
    M = z["cos"][:, rows][:, :, rows].astype(np.float64)                        # (n_ep, S, S)
    seg_len = z["seg_len"][:, [seg_names.index(s) for s in steps]]               # (n_ep, S)
    valid = seg_len > 0
    N = valid.sum(1)
    for i in np.where(N < len(steps))[0]:                                        # 없는 step 은 NaN (gsm8k)
        bad = ~valid[i]
        M[i, bad, :] = np.nan
        M[i, :, bad] = np.nan
    key = [f"{level}/{st}/{int(seed)}" for st, seed in zip(z["status"], z["seeds"])]
    return M, N, key, steps


# load_cache → common.load_cache_matrix, load_pred → common.load_pred


# ------------------------------------------------------------------ feature

def d_prev(M_i: np.ndarray, N_i: int) -> np.ndarray:
    """전이 t=2..N 의 d_t = M[t−2, t−1]. 1-based t 로 접근하도록 길이 S+1, [0], [1] 은 NaN."""
    d = np.full(M_i.shape[0] + 1, np.nan)
    for t in range(2, N_i + 1):
        d[t] = M_i[t - 2, t - 1]
    return d


def pick_tstar(P: np.ndarray, N_i: int):
    """t*: Δ_t = P_t − P_{t−1} 가 최소인 t (2..N). 떨어지는 step 이 없거나 P 에 NaN 이 있으면 None."""
    if N_i < 2 or np.isnan(P[:N_i]).any():
        return None
    delta = P[1:N_i] - P[:N_i - 1]
    t = int(np.argmin(delta)) + 2
    return t if delta[t - 2] < 0 else None


def within_e(d: np.ndarray, t: int, N_i: int):
    """d(t*) 와 나머지 전이(2..N, ≠t*) 평균. 나머지가 없으면 NaN."""
    others = [d[u] for u in range(2, N_i + 1) if u != t and not np.isnan(d[u])]
    if np.isnan(d[t]) or not others:
        return np.nan, np.nan
    return float(d[t]), float(np.mean(others))


# ------------------------------------------------------------------ 검정

# cohen_d, mwu → common


def wilcoxon_pos(e):
    """e 에 Wilcoxon signed-rank, H1: e > 0."""
    e = np.asarray(e, float)
    e = e[~np.isnan(e)]
    if len(e) < 5:
        return None
    r = stats.wilcoxon(e, alternative="greater")
    r2 = stats.wilcoxon(e, alternative="two-sided")
    ranks = stats.rankdata(np.abs(e))
    wp, wm = ranks[e > 0].sum(), ranks[e < 0].sum()
    rb = float((wp - wm) / (wp + wm)) if wp + wm > 0 else float("nan")
    return {"n": int(len(e)), "median": float(np.median(e)), "mean": float(e.mean()),
            "frac_pos": float((e > 0).mean()), "W": float(r.statistic), "p": float(r.pvalue),
            "p_two_sided": float(r2.pvalue), "rank_biserial": rb,
            "sig": bool(r2.pvalue < SIG_P and abs(rb) >= SIG_R)}


def ci95(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan, np.nan, len(x))
    m = x.mean()
    h = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return (float(m), float(m - h), float(m + h), int(len(x)))


# ------------------------------------------------------------------ main

def run(M, N, key, steps, pred, rng, out: Path):
    S = len(steps)
    idx_of = {k: i for i, k in enumerate(key)}
    D = {i: d_prev(M[i], int(N[i])) for i, k in enumerate(key) if k in pred}     # test 에 든 에피소드만
    is_f = {i: key[i].split("/")[-2] == "failure" for i in D}

    # (i) between: 전이별 failure vs success
    between = {}
    for t in range(2, S + 1):
        f = [D[i][t] for i in D if is_f[i]]
        s = [D[i][t] for i in D if not is_f[i]]
        r = mwu(f, s)
        if r:
            between[f"{steps[t - 2]}->{steps[t - 1]}"] = r

    # (ii) within: failure 의 t*, success 의 가짜 t*
    rows, fail_tstar_by_N = [], {}
    for i in D:
        if not is_f[i]:
            continue
        t = pick_tstar(pred[key[i]], int(N[i]))
        if t is None:
            continue
        fail_tstar_by_N.setdefault(int(N[i]), []).append(t)
        rows.append((i, t, False))
    for i in D:
        if is_f[i]:
            continue
        pool = fail_tstar_by_N.get(int(N[i]))
        if pool:
            rows.append((i, int(rng.choice(pool)), True))
    recs = []
    for i, t, pseudo in rows:
        v, b = within_e(D[i], t, int(N[i]))
        P = pred[key[i]]
        recs.append({"episode": key[i], "status": key[i].split("/")[-2], "seed": int(key[i].split("/")[-1]),
                     "N": int(N[i]), "tstar": t, "pseudo": pseudo,
                     "d_at": v, "d_base": b, "e": v - b if not np.isnan(v) else np.nan,
                     "P_tstar": float(P[t - 1]), "P_prev": float(P[t - 2])})
    df = pd.DataFrame(recs)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_episode.csv", index=False)
    F, Sx = df[df.status == "failure"], df[df.status == "success"]

    summary = {"n_failure_in_test": int(sum(is_f.values())), "n_success_in_test": int(len(D) - sum(is_f.values())),
               "n_failure_with_tstar": int(len(F)), "n_success_pseudo": int(len(Sx)),
               "tstar_hist_failure": {int(t): int(c) for t, c in F["tstar"].value_counts().sort_index().items()},
               "P_drop_at_tstar_failure": {"P_prev_mean": float(F.P_prev.mean()), "P_tstar_mean": float(F.P_tstar.mean())},
               "between": between,
               "within": {"failure": wilcoxon_pos(F["e"]), "success_pseudo": wilcoxon_pos(Sx["e"])}}

    # τ 정렬 곡선 (d, P)
    curve = []
    for st, sub in (("failure", F), ("success", Sx)):
        for tau in TAU:
            dv, pv = [], []
            for _, r in sub.iterrows():
                i = idx_of[r.episode]
                t = int(r.tstar) + int(tau)
                if 2 <= t <= r.N:
                    dv.append(D[i][t])
                if 1 <= t <= r.N:
                    pv.append(pred[key[i]][t - 1])
            m, lo, hi, n = ci95(dv)
            pm, plo, phi, pn = ci95(pv)
            curve.append({"status": st, "tau": int(tau), "d_mean": m, "d_lo": lo, "d_hi": hi, "n_d": n,
                          "P_mean": pm, "P_lo": plo, "P_hi": phi, "n_P": pn})
    cdf = pd.DataFrame(curve)
    cdf.to_csv(out / "aligned_curve.csv", index=False)

    # 행렬: 절대 step 평균 / τ 정렬 평균
    def mean_mat(idxs):
        return np.nanmean(np.stack([M[i] for i in idxs]), axis=0) if idxs else np.full((S, S), np.nan)
    abs_f = mean_mat([i for i in D if is_f[i]])
    abs_s = mean_mat([i for i in D if not is_f[i]])

    def aligned_mat(sub):
        W = len(TAU)
        acc = np.full((len(sub), W, W), np.nan)
        for n, (_, r) in enumerate(sub.iterrows()):
            i = idx_of[r.episode]
            for a, ta in enumerate(TAU):
                for b, tb in enumerate(TAU):
                    u, v = int(r.tstar) + int(ta), int(r.tstar) + int(tb)
                    if 1 <= u <= r.N and 1 <= v <= r.N:
                        acc[n, a, b] = M[i][u - 1, v - 1]
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)              # 창 모서리는 전부 NaN (τ 범위 밖)
            return np.nanmean(acc, axis=0)
    al_f, al_s = aligned_mat(F), aligned_mat(Sx)
    np.savez(out / "matrices.npz", abs_failure=abs_f, abs_success=abs_s, aligned_failure=al_f, aligned_success=al_s,
             tau=TAU, steps=np.array(steps))

    json.dump(summary, open(out / "summary.json", "w"), indent=1, ensure_ascii=False)
    return summary



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, default=None, help="pct_distance 의 pairs.npz")
    ap.add_argument("--cache", type=Path, nargs="+", default=None, help="pairs.npz 대신 latent/pct_vectors/<task>/<level> 캐시")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0, help="success 가짜 t* 추출 난수")
    a = ap.parse_args()

    if (a.pairs is None) == (a.cache is None):
        raise SystemExit("--pairs 또는 --cache 중 하나")
    M, N, key, steps = load_pairs(a.pairs) if a.pairs else load_cache(a.cache, a.tag)
    pred = load_pred(a.pred, steps)
    print(f"pairs: {len(key)} episodes, steps={steps}, N dist={dict(zip(*np.unique(N, return_counts=True)))}")
    print(f"pred : {len(pred)} episodes in test; joined {sum(k in pred for k in key)}")
    s = run(M, N, key, steps, pred, np.random.default_rng(a.seed), a.out)

    print(f"\n(i) between  failure vs success d_t per transition (MWU), test episodes failure {s['n_failure_in_test']} / success {s['n_success_in_test']}")
    for k, v in s["between"].items():
        print(f"  {k:22s} F={v['mean_f']:.4f} S={v['mean_s']:.4f} r={v['rank_biserial']:+.3f} d={v['cohen_d']:+.2f} "
              f"p_two={v['p_two_sided']:.1e}{'  *' if v['sig'] else ''}")
    print(f"\n(ii) within  d(t*) vs other transitions (Wilcoxon): failure with t* {s['n_failure_with_tstar']}/{s['n_failure_in_test']}, success pseudo {s['n_success_pseudo']}")
    print("  t* hist:", s["tstar_hist_failure"], " P_prev→P_t*:", {k: round(v, 3) for k, v in s["P_drop_at_tstar_failure"].items()})
    for g, w in s["within"].items():
        print(f"  {g:15s} " + (f"median e={w['median']:+.4f} frac>0={w['frac_pos']:.2f} r={w['rank_biserial']:+.3f} "
                                f"p_two={w['p_two_sided']:.1e}{'  *' if w['sig'] else ''}" if w else "n/a"))


if __name__ == "__main__":
    main()
