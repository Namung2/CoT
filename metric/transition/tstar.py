#!/usr/bin/env python
"""transition/ 3.6: status probe 로 잡은 실패 위치 t* 에 전이를 정렬해 Euclid 전이거리를 본다.
입력은 table.py 의 table_long.parquet 와 probing.py --label status 의 test_pred.parquet 둘뿐이다. 캐시를 읽지 않는다.

(a) 확실한 것 / 막힌 것
    확실: 위치별(3.5) 비교에서 성공·실패 전이거리가 갈린다. status probe 는 결과 정보가 step 마다 얼마나 읽히는지 준다.
    막힘: 위치별 비교는 실패 궤적의 "실제로 실패한 전이" 와 "멀쩡한 전이" 를 섞어 본다. 실패 위치는 에피소드마다 다르다.
(b) 이 스크립트가 답하는 질문
    실패 에피소드마다 probe 의 P(성공) 이 가장 크게 떨어지는 step t* 를 잡고, 전이를 τ = t − t* 로 정렬했을 때
    τ = 0 (t*−1 → t*) 전이거리가 성공 대조군과 다른가. 그리고 그 방향이 3.5 의 위치별 결과와 같은가.
(c) 세 단계 (교수님 2026-11 지시)
    1. probe 정확도      step 마다 AUC·accuracy·class 별 recall (seed 평균 ± std).            → probe_acc.csv
    2. t* 타당성         t* 분포, 낙폭 P_{t*−1} − P_{t*}, 낙폭 없는 에피소드 비율,
                        seed 2개 이상 test 에 든 에피소드에서 seed 별 t* 가 pooled t* 와 일치하는 비율.  → tstar_summary.json, tstar_hist.csv
    3. [주] 실패 안에서   실패 에피소드마다 t* 전이의 지표(euclid, share = euclid/L, cos, theta, align) 와 같은 에피소드의 나머지 전이 평균을 빼서
                        e = at − base, Wilcoxon. 자기 궤적 크기를 빼므로 성공·실패의 전체 크기 차이(2-1 의 L) 가 섞이지 않는다.
                        위치 보정: 전이 지표는 절대 위치마다 기본값이 달라 (Plan euclid τ 곡선 77–90) raw e 는 t* 분포가 만든 위치 효과를 안는다.
                        그래서 각 지표를 같은 (T, pos) 의 test 에피소드 전체(status 불문) 평균·표준편차로 z 표준화한 z_<m> 을 만들고
                        z 의 e 를 주 결과로 보고한다 (pos_ref.csv 에 참조값). raw 행은 같이 둔다.
                        성공 에피소드(가짜 t*) 에 같은 계산을 해 대조로 둔다 (효과가 없어야 정상).            → within.csv, within.json, per_episode.csv
    4. [보조] 성공과 비교  t* 자리에서 실패 vs 성공(가짜 t*) 지표별 MWU (3.5 의 위치별 비교를 실패 위치로 좁힌 것. 전체 크기 차이가 섞인다),
                        τ 정렬 곡선, 모형 success ~ log_euclid (+ τ).                        → at_tstar_between.csv, aligned_curve.csv, model_coef.csv

정의
    P_t      step t 마지막 토큰의 P(성공), seed 평균 (common.load_pred4 와 같은 규칙, 4토큰 에피소드 id).
    t*       argmin_t (P_t − P_{t−1}), t = 2..T. 떨어지는 step 이 없으면 (모든 Δ ≥ 0) 그 에피소드는 제외하고 개수를 남긴다.
    가짜 t*  성공 에피소드에는 같은 T 의 실패 t* 분포에서 하나 뽑아 준다 (distance_test.py 규약). 성공 자신의 낙폭 step 은 tstar_own 으로 따로 둔다.
    τ        전이 pos = k (k → k+1) 의 도착 step 은 k+1 이므로 τ = (k+1) − t* = pos + 1 − t*. τ = 0 이 t*−1 → t* 전이.
    창       τ ∈ TAU = −3..+2.
    d_at     τ = 0 의 euclid.  d_base = 같은 에피소드의 나머지 전이 평균.  e = d_at − d_base.
    L_pre / L_post   τ < 0 / τ > 0 전이거리 합 (t* 앞·뒤 이동량). 앞 구간 = step 1..t*−1, 뒤 구간 = step t*..T.
    normD_pre/post   앞·뒤 구간의 순변위 ‖v_{t*−1} − v_1‖, ‖v_T − v_{t*}‖ (벡터 캐시 필요: meta.json caches 를 CACHE_ROOTS 에서 찾음, --no-cache 로 생략)
    tort_pre/post    = L / normD, 구간에 전이가 2개 이상인 에피소드만 (1개면 항상 1).   theta_pre/post = 구간 안 꺾임각 평균.
                     "t* 이후 tortuosity" (11-05 지시): 무너진 뒤 궤적이 더 돌아가는가.

T 고정
    --T (기본 DEFAULT_T: plan·decompose 5, gsm8k·gsmplus 4) 인 에피소드만 쓴다. T 층화 검정은 하지 않는다 (stats.py 와 다름).
    --T all 이면 T 를 섞되 가짜 t* 는 같은 T 의 실패 풀에서 뽑는다.
    --T each 면 test 모집단에서 실패 에피소드가 --min-fail (기본 20) 이상인 T 마다 따로 돌려 <out>/T<k>/ 에 전체 산출물을 쓰고,
    T 별 핵심 숫자를 <out>/by_T.csv 에, τ 정렬 곡선을 figures/<dataset>/tstar_aligned_by_T.png 에 나란히 모은다 (어느 T 를 고정할지 보기 위함).
    모집단은 is_test == 1 (probe test 에 든 에피소드) 이고, 실패는 t* 가 있는 것만.

검정·모형
    MWU      τ 마다 failure vs success(pseudo) 의 euclid, common.mwu (r > 0 이면 실패가 멂). 별표 * < .05, ** < .01, *** < .001 (양측),
             sig 는 common 규칙 (p_two < 0.05 and |r| ≥ 0.1).
    within   e 에 Wilcoxon signed-rank (실패 / 성공 가짜 t*). 성공 쪽은 효과가 없어야 정상.
    모형     y = success (1/0), x = log_euclid.
             (i)   τ=0 행만: logit  success ~ log_euclid.
             (ii)  창 전체:  GEE Binomial  success ~ log_euclid + C(tau), cluster = episode, Independence 작업상관 + robust(sandwich) SE.
                   success 는 에피소드 안에서 상수라 (1|episode) random intercept 는 발산하고, Exchangeable 작업상관도 ρ→1 로 0 나눗셈이 난다.
                   에피소드 반복은 sandwich SE 가 흡수한다. 이것이 보고용 모형.
             (iii) 창 전체:  Bayesian GLMM  success ~ log_euclid + (1|tau)  (statsmodels BinomialBayesMixedGLM, VB). 교수님 식 그대로이지만
                   에피소드 반복 행을 독립으로 보므로 SE 가 크게 과소 (gsmplus 에서 se 0.011) — --glmm 으로만 켜고 참고용으로 둔다.
             계수는 log_euclid 1 단위(거리 e 배) 당 log-odds 와 OR, 그리고 1 SD 당 OR.
    between  같은 모집단에서 절대 위치 pos 별 failure vs success MWU (3.5 와 같은 꼴). 방향 비교용: τ=0 의 r 부호 vs pos = mode(t*)−1 의 r 부호.

산출물 (--out, 기본 metric/transition/output/<dataset>/tstar/)   ※ tstar_summary.json 이 있으면 --force 없이는 중단.
    probe_acc.csv        target, auc_mean, auc_std, acc_mean, acc_std, recall_success_mean, recall_failure_mean, n_success, n_failure, n_seeds
    per_episode.csv      episode, status, T, tstar, pseudo, tstar_own, P_prev, P_tstar, <m>_at, <m>_base, e_<m> (m = euclid cos theta align share 와 z_ 판),
                         L, L_pre, L_post, n_pre, n_post, d_at/d_base/e (= euclid 별칭)
    within.csv           metric (z_euclid … z_share, euclid … share), group (failure | success_pseudo), n, at_mean, base_mean, e_median, e_mean, frac_pos, r, p_two, stars, sig
    pos_ref.csv          T, pos, metric, mean, sd, n — z 표준화 참조값
    at_tstar_between.csv metric, n_f, n_s, mean_f, mean_s, r, p_two, cohen_d, stars, sig
    tstar_hist.csv       status, tstar, n
    aligned_curve.csv    status, tau, d_mean, d_lo, d_hi, n_d, P_mean, P_lo, P_hi, n_P, + (failure 행에) mwu r, p_two, cohen_d, stars, sig
    between_abs.csv      pos, mean_f, mean_s, r, p_two, cohen_d, stars, sig
    within.json          failure / success_pseudo / failure_share / success_pseudo_share Wilcoxon (euclid 와 share 만; 표는 within.csv)
    prepost.csv          metric (L_pre, d_at, L_post, normD_pre, normD_post, tort_pre, tort_post, theta_pre, theta_post), n_f, n_s, mean_f, mean_s, r, p_two, stars
    model_coef.csv       model, term, coef, se, ci_lo, ci_hi, p, OR, OR_per_sd, n_obs, n_episodes
    tstar_summary.json   n, 제외, t* 분포, 낙폭, seed 일치율, 방향 비교, 실행 정보
    그림 metric/transition/figures/<dataset>/tstar_aligned.png   위: euclid ± 95 % CI by τ (실패 vs 성공 가짜 t*, 별표),  아래: P by τ
         metric/transition/figures/tstar_aligned_all.png          데이터셋 여러 개면 위 패널만 1×n

Usage (레포 루트, cot_llm313. CPU, 데이터셋당 1 분 안쪽; GLMM 포함 2–3 분)
    python metric/transition/tstar.py --dataset plan decompose gsmplus gsm8k
    python metric/transition/tstar.py --dataset gsm8k --T all --force
    python metric/transition/tstar.py --dataset gsmplus gsm8k --T each --force      # T 마다 따로 + by_T.csv
    python metric/transition/tstar.py --dataset gsmplus --glmm --force
    python metric/transition/tstar.py --dataset plan --pred-root /home/sunwoolee/namung_cot/predict/output --force
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import ROOT, TRANSITION_OUT, TRANSITION_OUTPUT, DATASET_NAME, COLOR, SIG_P, SIG_R, mwu, load_last_vectors   # noqa: E402

DEFAULT_PRED = {"plan": "plan_status_notitle_last_token", "decompose": "decompose_status_notitle_last_token",
                "gsm8k": "gsm8k_status_last_token", "gsmplus": "gsmplus_status_last_token"}
DEFAULT_T = {"plan": 5, "decompose": 5, "gsm8k": 4, "gsmplus": 4}
PRED_ROOTS = [ROOT / "predict" / "output", ROOT.parent / "namung_cot" / "predict" / "output"]   # cot/ 에는 predict/ 가 없어 namung_cot 로 폴백
CACHE_ROOTS = [ROOT, ROOT.parent / "namung_cot"]                                                  # meta.json 의 caches (latent/pct_vectors/...) 를 붙일 루트
TAU = np.arange(-3, 3)
COL = {"failure": COLOR["failure"], "success": COLOR["success"]}


# ------------------------------------------------------------------ 헬퍼

def stars(p) -> str:
    if p is None or np.isnan(p):
        return ""
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else ""


def ci95(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float(x.mean()) if len(x) else np.nan, np.nan, np.nan, int(len(x)))
    m, h = x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return (float(m), float(m - h), float(m + h), int(len(x)))


def find_pred(dataset: str, pred_root: Path | None) -> Path:
    roots = [pred_root] if pred_root else PRED_ROOTS
    for r in roots:
        p = r / DEFAULT_PRED[dataset] / "test_pred.parquet"
        if p.exists():
            return p
    raise SystemExit(f"{dataset}: test_pred.parquet 를 {[str(r) for r in roots]} 아래에서 못 찾음 (--pred-root)")


def load_status_pred(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    for c in ("probe", "target", "episode"):
        df[c] = df[c].astype(str)
    df = df[df["probe"] == "status"].copy()
    df["t"] = df["target"].map(lambda s: int(s.split("_")[1]) if s.startswith("step_") else np.nan)
    return df


def pick_tstar(P: np.ndarray, T: int):
    """t* = argmin_t (P_t − P_{t−1}), t = 2..T. 떨어지는 step 이 없거나 NaN 이 있으면 None."""
    if T < 2 or len(P) < T or np.isnan(P[:T]).any():
        return None
    delta = P[1:T] - P[:T - 1]
    t = int(np.argmin(delta)) + 2
    return t if delta[t - 2] < 0 else None


def wilcoxon_pos(e):
    e = np.asarray(e, float)
    e = e[~np.isnan(e)]
    if len(e) < 5:
        return None
    r2 = sps.wilcoxon(e, alternative="two-sided")
    ranks = sps.rankdata(np.abs(e))
    wp, wm = ranks[e > 0].sum(), ranks[e < 0].sum()
    rb = float((wp - wm) / (wp + wm)) if wp + wm > 0 else float("nan")
    return {"n": int(len(e)), "median": float(np.median(e)), "mean": float(e.mean()), "frac_pos": float((e > 0).mean()),
            "p_two_sided": float(r2.pvalue), "rank_biserial": rb, "stars": stars(r2.pvalue),
            "sig": bool(r2.pvalue < SIG_P and abs(rb) >= SIG_R)}


def mwu_row(f, s) -> dict:
    r = mwu(f, s)
    if r is None:
        return {"n_f": int(np.isfinite(np.asarray(f, float)).sum()), "n_s": int(np.isfinite(np.asarray(s, float)).sum()),
                "mean_f": np.nan, "mean_s": np.nan, "r": np.nan, "p_two": np.nan, "cohen_d": np.nan, "stars": "", "sig": False}
    return {"n_f": r["n_f"], "n_s": r["n_s"], "mean_f": r["mean_f"], "mean_s": r["mean_s"], "r": r["rank_biserial"],
            "p_two": r["p_two_sided"], "cohen_d": r["cohen_d"], "stars": stars(r["p_two_sided"]), "sig": r["sig"]}


# ------------------------------------------------------------------ 1. probe 정확도

def probe_accuracy(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (tgt, seed), g in pred.groupby(["target", "seed"]):
        y, p = g["y"].to_numpy(int), g["p"].to_numpy(float)
        if y.min() == y.max():
            continue
        yhat = p >= 0.5
        rows.append({"target": tgt, "seed": seed, "auc": roc_auc_score(y, p), "acc": float((yhat == y).mean()),
                     "recall_success": float(yhat[y == 1].mean()), "recall_failure": float((~yhat[y == 0]).mean()),
                     "n_success": int((y == 1).sum()), "n_failure": int((y == 0).sum())})
    df = pd.DataFrame(rows)
    agg = df.groupby("target").agg(auc_mean=("auc", "mean"), auc_std=("auc", "std"), acc_mean=("acc", "mean"), acc_std=("acc", "std"),
                                   recall_success_mean=("recall_success", "mean"), recall_failure_mean=("recall_failure", "mean"),
                                   n_success=("n_success", "sum"), n_failure=("n_failure", "sum"), n_seeds=("seed", "nunique")).reset_index()
    order = {t: (int(t.split("_")[1]) if t.startswith("step_") else 999) for t in agg["target"]}
    return agg.assign(_o=agg["target"].map(order)).sort_values("_o").drop(columns="_o").reset_index(drop=True)


# ------------------------------------------------------------------ 2. t*

def p_matrix(pred: pd.DataFrame, per_seed: bool = False):
    """episode → P 배열 (S,). per_seed 면 (episode, seed) → P."""
    d = pred.dropna(subset=["t"])
    S = int(d["t"].max())
    keys = ["episode", "seed"] if per_seed else ["episode"]
    agg = d.groupby(keys + ["t"])["p"].mean().reset_index()
    out = {}
    for k, g in agg.groupby(keys):
        P = np.full(S, np.nan)
        P[g["t"].to_numpy(int) - 1] = g["p"].to_numpy(float)
        out[k if per_seed else k[0]] = P
    return out


def assign_tstar(ep: pd.DataFrame, P: dict, rng: np.random.Generator):
    """ep: episode, status, T (test 모집단). 실패 → 실제 t*, 성공 → 같은 T 의 실패 풀에서 가짜 t*. tstar_own = 자기 낙폭 step (성공 참고용)."""
    recs, pools, n_fail_nodrop = [], {}, 0
    for r in ep.itertuples(index=False):
        own = pick_tstar(P[r.episode], int(r.T))
        if r.status == 0:
            if own is None:
                n_fail_nodrop += 1
                continue
            pools.setdefault(int(r.T), []).append(own)
            recs.append({"episode": r.episode, "status": "failure", "T": int(r.T), "tstar": own, "pseudo": False, "tstar_own": own})
        else:
            recs.append({"episode": r.episode, "status": "success", "T": int(r.T), "tstar": None, "pseudo": True, "tstar_own": own})
    n_succ_nopool = 0
    for rec in recs:
        if rec["status"] == "success":
            pool = pools.get(rec["T"])
            if pool:
                rec["tstar"] = int(rng.choice(pool))
            else:
                n_succ_nopool += 1
    df = pd.DataFrame([r for r in recs if r["tstar"] is not None])
    df["tstar"] = df["tstar"].astype(int)
    df["P_prev"] = [float(P[e][t - 2]) for e, t in zip(df["episode"], df["tstar"])]
    df["P_tstar"] = [float(P[e][t - 1]) for e, t in zip(df["episode"], df["tstar"])]
    return df, {"n_failure_no_drop": n_fail_nodrop, "n_success_no_pool": n_succ_nopool}


def seed_agreement(ep_df: pd.DataFrame, P_seed: dict) -> dict:
    """실패 에피소드 중 test 에 seed ≥ 2 로 든 것: seed 별 t* 가 pooled t* 와 같은 비율 (seed 단위), 전 seed 일치 에피소드 비율."""
    F = ep_df[ep_df.status == "failure"].set_index("episode")
    by_ep = {}
    for (e, s), P in P_seed.items():
        if e in F.index:
            by_ep.setdefault(e, []).append(pick_tstar(P, int(F.at[e, "T"])))
    multi = {e: v for e, v in by_ep.items() if len(v) >= 2}
    if not multi:
        return {"n_episodes_multi_seed": 0}
    seed_hits, seed_n, ep_all = 0, 0, 0
    for e, v in multi.items():
        t0 = int(F.at[e, "tstar"])
        hits = [x == t0 for x in v]
        seed_hits += sum(hits); seed_n += len(hits); ep_all += all(hits)
    return {"n_episodes_multi_seed": len(multi), "frac_seed_tstar_eq_pooled": seed_hits / seed_n,
            "frac_episodes_all_seeds_agree": ep_all / len(multi)}


# ------------------------------------------------------------------ 3. τ 정렬

def align(long: pd.DataFrame, ep_df: pd.DataFrame) -> pd.DataFrame:
    m = long.merge(ep_df[["episode", "status", "tstar", "pseudo"]].rename(columns={"status": "grp"}), on="episode", how="inner")
    m["tau"] = m["pos"] + 1 - m["tstar"]
    return m


METRICS = ("euclid", "cos", "theta", "align")      # table_long 의 전이별 지표. theta 는 도착점 꺾임 (τ=0 행 = t* 에서의 꺾임), 마지막 전이는 NaN
RAW_METRICS = METRICS + ("share",)                  # share = euclid / L (에피소드 전이거리 합) — 크기 정규화
Z_METRICS = tuple(f"z_{m}" for m in RAW_METRICS)    # 위치별 표준화 (같은 T·pos 의 test 에피소드 전체 평균·표준편차)
WITHIN_METRICS = Z_METRICS + RAW_METRICS            # 보고 순서: z 가 주


def add_share_and_z(al: pd.DataFrame):
    """전이 행에 share 와 z_<m> 을 붙인다. z 는 (T, pos) 층 안에서 status 를 가리지 않은 전체 에피소드의 평균·표준편차로 표준화.
    반환 (al, ref): ref = T, pos, metric, mean, sd, n (pos_ref.csv)."""
    al = al.copy()
    al["share"] = al["euclid"] / al.groupby("episode")["euclid"].transform("sum")
    refs = []
    for m in RAW_METRICS:
        g = al.groupby(["T", "pos"])[m]
        mu, sd, n = g.transform("mean"), g.transform(lambda x: x.std(ddof=1)), g.transform("count")
        al[f"z_{m}"] = (al[m] - mu) / sd
        r = al.groupby(["T", "pos"])[m].agg(["mean", "std", "count"]).reset_index().rename(columns={"std": "sd", "count": "n"})
        refs.append(r.assign(metric=m))
    return al, pd.concat(refs, ignore_index=True)[["T", "pos", "metric", "mean", "sd", "n"]]


def per_episode_features(al: pd.DataFrame, ep_df: pd.DataFrame) -> pd.DataFrame:
    """에피소드별: 지표마다 <m>_at (τ=0), <m>_base (나머지 전이 평균), e_<m> = at − base  (m = RAW_METRICS + Z_METRICS).
    L, L_pre / L_post = 전체 / t* 앞 / 뒤 전이거리 합.  d_at, d_base, e 는 euclid 의 별칭 (이전 산출물과 호환)."""
    cols = list(WITHIN_METRICS)
    at0 = al[al.tau == 0].groupby("episode")[cols].mean().add_suffix("_at")
    base = al[al.tau != 0].groupby("episode")[cols].mean().add_suffix("_base")
    L = al.groupby("episode")["euclid"].sum().rename("L")
    pre = al[al.tau < 0].groupby("episode")["euclid"].sum().rename("L_pre")
    post = al[al.tau > 0].groupby("episode")["euclid"].sum().rename("L_post")
    npre = al[al.tau < 0].groupby("episode").size().rename("n_pre")
    npost = al[al.tau > 0].groupby("episode").size().rename("n_post")
    f = pd.concat([at0, base, L, pre, post, npre, npost], axis=1).reset_index().rename(columns={"index": "episode"})
    out = ep_df.merge(f, on="episode", how="left")
    for m in cols:
        out[f"e_{m}"] = out[f"{m}_at"] - out[f"{m}_base"]
    out["d_at"], out["d_base"], out["e"] = out["euclid_at"], out["euclid_base"], out["e_euclid"]
    return out


def within_table(feat: pd.DataFrame) -> pd.DataFrame:
    """주 분석: 실패 에피소드 안에서 t* 전이 vs 나머지 전이 (지표별 Wilcoxon on e_<m>). 성공(가짜 t*) 은 대조. z_ 행이 위치 보정본."""
    rows = []
    for m in WITHIN_METRICS:
        for st, grp in (("failure", "failure"), ("success_pseudo", "success")):
            sub = feat[feat.status == grp]
            w = wilcoxon_pos(sub[f"e_{m}"]) or {}
            rows.append({"metric": m, "group": st, "n": w.get("n", int(sub[f"e_{m}"].notna().sum())),
                         "at_mean": float(sub[f"{m}_at"].mean()), "base_mean": float(sub[f"{m}_base"].mean()),
                         "e_median": w.get("median", np.nan), "e_mean": w.get("mean", np.nan), "frac_pos": w.get("frac_pos", np.nan),
                         "r": w.get("rank_biserial", np.nan), "p_two": w.get("p_two_sided", np.nan), "stars": w.get("stars", ""), "sig": w.get("sig", False)})
    return pd.DataFrame(rows)


def at_tstar_between(feat: pd.DataFrame) -> pd.DataFrame:
    """보조: t* 자리에서 실패 vs 성공(가짜 t*), 지표별 MWU. z_ 행이 위치 보정본."""
    rows = []
    for m in WITHIN_METRICS:
        r = mwu_row(feat.loc[feat.status == "failure", f"{m}_at"], feat.loc[feat.status == "success", f"{m}_at"])
        rows.append({"metric": m, **r})
    return pd.DataFrame(rows)


def aligned_curve(al: pd.DataFrame, ep_df: pd.DataFrame, P: dict) -> pd.DataFrame:
    rows = []
    for st in ("failure", "success"):
        sub = al[al.grp == st]
        eps = ep_df[ep_df.status == st]
        for tau in TAU:
            d = sub.loc[sub.tau == tau, "euclid"].to_numpy(float)
            t = eps["tstar"].to_numpy(int) + int(tau)
            ok = (t >= 1) & (t <= eps["T"].to_numpy(int))
            pv = [P[e][tt - 1] for e, tt in zip(eps["episode"].to_numpy()[ok], t[ok])]
            m, lo, hi, n = ci95(d)
            pm, plo, phi, pn = ci95(pv)
            rows.append({"status": st, "tau": int(tau), "d_mean": m, "d_lo": lo, "d_hi": hi, "n_d": n,
                         "P_mean": pm, "P_lo": plo, "P_hi": phi, "n_P": pn})
    df = pd.DataFrame(rows)
    for tau in TAU:
        f = al.loc[(al.grp == "failure") & (al.tau == tau), "euclid"]
        s = al.loc[(al.grp == "success") & (al.tau == tau), "euclid"]
        r = mwu_row(f, s)
        i = df.index[(df.status == "failure") & (df.tau == tau)][0]
        for k in ("r", "p_two", "cohen_d", "stars", "sig"):
            df.loc[i, k] = r[k]
    return df


def between_abs(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pos, d in long.groupby("pos"):
        r = mwu_row(d.loc[d.status == 0, "euclid"], d.loc[d.status == 1, "euclid"])
        rows.append({"pos": int(pos), "transition": f"S{pos}->S{pos + 1}", **r})
    return pd.DataFrame(rows)


PREPOST_METRICS = ("L_pre", "d_at", "L_post", "normD_pre", "normD_post", "tort_pre", "tort_post", "theta_pre", "theta_post")


def load_vectors_for(dataset: str, episodes: set[str], log):
    """table meta.json 의 caches 를 CACHE_ROOTS 에서 찾아 q=100 벡터를 읽고 {episode: (T_cache, d) float32} 로 돌려준다. 못 찾으면 None."""
    meta = json.load(open(TRANSITION_OUTPUT / dataset / "meta.json"))
    dirs = []
    for c in meta.get("caches") or []:
        hit = next((r / c for r in CACHE_ROOTS if (r / c).is_dir()), None)
        if hit is None:
            log(f"  [warn] 캐시 {c} 를 {[str(r) for r in CACHE_ROOTS]} 아래에서 못 찾음 — tortuosity 생략")
            return None
        dirs.append(hit)
    X, eps, _, seg_names, _ = load_last_vectors(dirs, meta.get("tag"))
    if seg_names and seg_names[-1] == "answer":
        X = X[:, :-1]
    return {e: X[i] for i, e in enumerate(eps) if e in episodes}


def add_prepost_shape(feat: pd.DataFrame, al: pd.DataFrame, vec: dict | None) -> pd.DataFrame:
    """t* 앞(step 1..t*−1) / 뒤(step t*..T) 구간의 순변위 normD, tortuosity = L / normD (전이 2개 이상일 때만), 평균 꺾임각.
    theta_pre = τ<0 행의 theta (step 2..t*−1 의 꺾임), theta_post = τ>0 행의 theta (step t*+1..T−1 의 꺾임)."""
    feat = feat.copy()
    th = al.dropna(subset=["theta"])
    feat = feat.merge(th[th.tau < 0].groupby("episode")["theta"].mean().rename("theta_pre"), on="episode", how="left")
    feat = feat.merge(th[th.tau > 0].groupby("episode")["theta"].mean().rename("theta_post"), on="episode", how="left")
    for c in ("normD_pre", "normD_post", "tort_pre", "tort_post"):
        feat[c] = np.nan
    if vec is None:
        return feat
    npre, npost = np.full(len(feat), np.nan), np.full(len(feat), np.nan)
    for i, r in enumerate(feat.itertuples(index=False)):
        v = vec.get(r.episode)
        if v is None:
            continue
        t, T = int(r.tstar), int(r.T)
        npre[i] = float(np.linalg.norm(v[t - 2] - v[0]))          # step 1 → step t*−1
        npost[i] = float(np.linalg.norm(v[T - 1] - v[t - 1]))     # step t* → step T
    feat["normD_pre"], feat["normD_post"] = npre, npost
    ok_pre, ok_post = feat["n_pre"].fillna(0) >= 2, feat["n_post"].fillna(0) >= 2
    feat.loc[ok_pre, "tort_pre"] = feat.loc[ok_pre, "L_pre"] / feat.loc[ok_pre, "normD_pre"]
    feat.loc[ok_post, "tort_post"] = feat.loc[ok_post, "L_post"] / feat.loc[ok_post, "normD_post"]
    return feat


def prepost(feat: pd.DataFrame) -> pd.DataFrame:
    """t* 앞/뒤 구간 지표, 실패 vs 성공(가짜 t*) MWU. tort_* 는 전이 2개 이상인 에피소드만 (전이 1개면 정확히 1)."""
    rows = []
    for col in PREPOST_METRICS:
        if col not in feat:
            continue
        r = mwu_row(feat.loc[feat.status == "failure", col], feat.loc[feat.status == "success", col])
        rows.append({"metric": col, **r})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 모형

def fit_models(al: pd.DataFrame, use_glmm: bool, log) -> pd.DataFrame:
    d = al[al.tau.isin(TAU)].dropna(subset=["log_euclid"]).copy()
    d["success"] = (d.grp == "success").astype(int)
    d["tau_c"] = d["tau"].astype(int).astype(str)
    sd = float(d["log_euclid"].std(ddof=1))
    rows = []

    def add(model, res_params, res_bse, pval, n_obs, n_ep, term="log_euclid"):
        b, se = float(res_params), float(res_bse)
        lo, hi = b - 1.96 * se, b + 1.96 * se
        rows.append({"model": model, "term": term, "coef": b, "se": se, "ci_lo": lo, "ci_hi": hi, "p": float(pval),
                     "OR": np.exp(b), "OR_lo": np.exp(lo), "OR_hi": np.exp(hi), "OR_per_sd": np.exp(b * sd),
                     "n_obs": int(n_obs), "n_episodes": int(n_ep), "stars": stars(pval)})

    z = d[d.tau == 0]
    try:
        r = smf.logit("success ~ log_euclid", z).fit(disp=0)
        add("logit_tau0", r.params["log_euclid"], r.bse["log_euclid"], r.pvalues["log_euclid"], r.nobs, z.episode.nunique())
    except Exception as ex:                                            # noqa: BLE001
        log(f"  [warn] logit τ=0 실패: {ex}")

    try:
        r = smf.gee("success ~ log_euclid + C(tau_c, Treatment('0'))", groups="episode", data=d,
                    family=sm.families.Binomial(), cov_struct=sm.cov_struct.Independence()).fit()
        add("gee_window", r.params["log_euclid"], r.bse["log_euclid"], r.pvalues["log_euclid"], r.nobs, d.episode.nunique())
    except Exception as ex:                                            # noqa: BLE001
        log(f"  [warn] GEE 실패: {ex}")

    if use_glmm:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = sm.BinomialBayesMixedGLM.from_formula("success ~ log_euclid", {"tau": "0 + C(tau_c)"}, d)
                r = m.fit_vb()
            i = list(r.model.exog_names).index("log_euclid")
            b, se = r.fe_mean[i], r.fe_sd[i]
            p = 2 * sps.norm.sf(abs(b / se))
            add("glmm_tau_re", b, se, p, len(d), d.episode.nunique())
        except Exception as ex:                                        # noqa: BLE001
            log(f"  [warn] GLMM 실패: {ex}")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 그림

def draw_panel(ax, curve: pd.DataFrame, title: str, show_stars: bool = True):
    for st in ("failure", "success"):
        c = curve[curve.status == st]
        ax.errorbar(c.tau, c.d_mean, yerr=[c.d_mean - c.d_lo, c.d_hi - c.d_mean], marker="o", ms=4, capsize=3,
                    color=COL[st], label=st if st == "failure" else "success (pseudo t*)")
    f = curve[curve.status == "failure"]
    top = np.nanmax(np.r_[curve.d_hi.to_numpy(float), curve.d_mean.to_numpy(float)])
    if show_stars:
        for _, r in f.iterrows():
            if isinstance(r.get("stars"), str) and r["stars"]:
                ax.text(r.tau, top * 1.01, r["stars"], ha="center", va="bottom", fontsize=9)
        lo = np.nanmin(np.r_[curve.d_lo.to_numpy(float), curve.d_mean.to_numpy(float)])
        ax.set_ylim(top=top + 0.08 * (top - lo))
    ax.axvline(0, color="gray", lw=0.8, ls="--")
    ax.set_xticks(TAU)
    ax.set_xticklabels([f"{t:+d}" if t else "t*" for t in TAU])
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("τ = step − t*")
    ax.set_ylabel("Euclid (k→k+1)")


def draw(curve: pd.DataFrame, dataset: str, T, path: Path):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.2, 5.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    draw_panel(a1, curve, f"{DATASET_NAME.get(dataset, dataset)} (T={T})")
    a1.legend(fontsize=8, frameon=False)
    for st in ("failure", "success"):
        c = curve[curve.status == st]
        a2.errorbar(c.tau, c.P_mean, yerr=[c.P_mean - c.P_lo, c.P_hi - c.P_mean], marker="o", ms=4, capsize=3, color=COL[st])
    a2.axhline(0.5, color="gray", lw=0.8, ls=":")
    a2.axvline(0, color="gray", lw=0.8, ls="--")
    a2.set_ylabel("P(success)")
    a2.set_xlabel("τ = step − t*")
    a1.set_xlabel("")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ main

def run_dataset(dataset: str, a, rng: np.random.Generator, T=None, out: Path | None = None, fig_path: Path | None = None):
    """반환 (curve, summary, coef). T / out / fig_path 를 주면 --T / 기본 경로 대신 쓴다 (--T each 용)."""
    t0 = time.time()
    out = out or a.out or TRANSITION_OUTPUT / dataset / "tstar"
    fig_path = fig_path or TRANSITION_OUT / dataset / "tstar_aligned.png"
    if (out / "tstar_summary.json").exists() and not a.force:
        print(f"[{dataset}] {out}/tstar_summary.json 있음 — --force 없이는 중단")
        return None, None, None
    out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(f"[{dataset}] {s}")                                    # noqa: E731

    long = pd.read_parquet(TRANSITION_OUTPUT / dataset / "table_long.parquet")
    long["episode"] = long["episode"].astype(str)
    pred_path = find_pred(dataset, a.pred_root)
    pred = load_status_pred(pred_path)
    log(f"table_long {long.episode.nunique()} ep, pred {pred_path} ({pred.episode.nunique()} ep)")

    # 1. probe 정확도 (test_pred 전체, T 와 무관)
    acc = probe_accuracy(pred)
    acc.to_csv(out / "probe_acc.csv", index=False)

    # 모집단: is_test, T 고정
    if T is None:
        T = a.T if a.T is not None else DEFAULT_T[dataset]
    sub = long[long.is_test == 1]
    if T != "all":
        sub = sub[sub["T"] == int(T)]
    ep = sub.drop_duplicates("episode")[["episode", "status", "T"]].reset_index(drop=True)
    P = p_matrix(pred)
    ep = ep[ep.episode.isin(P)]
    sub = sub[sub.episode.isin(ep.episode)]
    log(f"모집단 T={T}: success {int((ep.status == 1).sum())} / failure {int((ep.status == 0).sum())}")

    # 2. t*
    ep_df, excl = assign_tstar(ep, P, rng)
    agree = seed_agreement(ep_df, p_matrix(pred, per_seed=True))
    F = ep_df[ep_df.status == "failure"]
    Sx = ep_df[ep_df.status == "success"]
    hist = ep_df.groupby(["status", "tstar"]).size().rename("n").reset_index()
    hist.to_csv(out / "tstar_hist.csv", index=False)
    own_hist = Sx.dropna(subset=["tstar_own"]).groupby("tstar_own").size()

    # 3. τ 정렬
    al = align(sub, ep_df)
    al, pos_ref = add_share_and_z(al)
    pos_ref.to_csv(out / "pos_ref.csv", index=False)
    feat = per_episode_features(al, ep_df)
    vec = None if a.no_cache else load_vectors_for(dataset, set(feat.episode), log)
    feat = add_prepost_shape(feat, al, vec)
    feat.to_csv(out / "per_episode.csv", index=False)
    vec_cov = {"n_cache_episodes": len(vec) if vec else 0,
               "n_failure_with_vec": int(feat.loc[feat.status == "failure", "normD_post"].notna().sum()),
               "n_success_with_vec": int(feat.loc[feat.status == "success", "normD_post"].notna().sum()),
               "note": "캐시(latent/pct_vectors, 2026-11-13 재추출) 는 table_long 의 부분 집합 — normD/tort_* 는 캐시에 있는 에피소드만"}
    curve = aligned_curve(al, ep_df, P)
    curve.to_csv(out / "aligned_curve.csv", index=False)
    wt = within_table(feat)
    wt.to_csv(out / "within.csv", index=False)
    within = {"failure": wilcoxon_pos(feat.loc[feat.status == "failure", "e"]),
              "success_pseudo": wilcoxon_pos(feat.loc[feat.status == "success", "e"]),
              "failure_share": wilcoxon_pos(feat.loc[feat.status == "failure", "e_share"]),
              "success_pseudo_share": wilcoxon_pos(feat.loc[feat.status == "success", "e_share"]),
              "failure_z_euclid": wilcoxon_pos(feat.loc[feat.status == "failure", "e_z_euclid"]),
              "success_pseudo_z_euclid": wilcoxon_pos(feat.loc[feat.status == "success", "e_z_euclid"])}
    json.dump(within, open(out / "within.json", "w"), indent=1, ensure_ascii=False)
    atb = at_tstar_between(feat)
    atb.to_csv(out / "at_tstar_between.csv", index=False)
    pp = prepost(feat)
    pp.to_csv(out / "prepost.csv", index=False)
    bet = between_abs(sub)
    bet.to_csv(out / "between_abs.csv", index=False)
    coef = fit_models(al, a.glmm, log)
    coef.to_csv(out / "model_coef.csv", index=False)

    # 방향 비교: τ=0 r 부호 vs 절대 위치 pos = mode(t*) − 1 의 r 부호
    tau0 = curve[(curve.status == "failure") & (curve.tau == 0)].iloc[0]
    mode_t = int(F["tstar"].mode().iloc[0]) if len(F) else None
    pos_row = bet[bet.pos == (mode_t - 1)] if mode_t else pd.DataFrame()
    direction = {"tau0_r": float(tau0["r"]), "tau0_stars": tau0["stars"], "mode_tstar": mode_t,
                 "abs_pos": (mode_t - 1) if mode_t else None,
                 "abs_r": float(pos_row["r"].iloc[0]) if len(pos_row) else None,
                 "abs_stars": pos_row["stars"].iloc[0] if len(pos_row) else None}
    direction["agree"] = bool(np.sign(direction["tau0_r"]) == np.sign(direction["abs_r"])) if direction["abs_r"] is not None else None

    summary = {"dataset": dataset, "T": T, "pred": str(pred_path), "table_long": str(TRANSITION_OUTPUT / dataset / "table_long.parquet"),
               "n_success_test": int((ep.status == 1).sum()), "n_failure_test": int((ep.status == 0).sum()),
               "n_failure_with_tstar": int(len(F)), "n_success_pseudo": int(len(Sx)), **excl,
               "frac_failure_with_drop": float(len(F) / max(1, (ep.status == 0).sum())),
               "frac_success_with_own_drop": float(Sx["tstar_own"].notna().mean()) if len(Sx) else None,
               "tstar_hist_failure": {int(k): int(v) for k, v in F["tstar"].value_counts().sort_index().items()},
               "tstar_own_hist_success": {int(k): int(v) for k, v in own_hist.items()},
               "P_drop_failure": {"P_prev_mean": float(F.P_prev.mean()), "P_tstar_mean": float(F.P_tstar.mean()),
                                  "drop_mean": float((F.P_prev - F.P_tstar).mean())},
               "P_drop_success_own": None, "seed_agreement": agree, "direction_vs_3_5": direction,
               "within": within, "vectors_coverage": vec_cov, "tau": TAU.tolist(), "created": datetime.now().isoformat(timespec="seconds"),
               "elapsed_s": round(time.time() - t0, 1)}
    so = Sx.dropna(subset=["tstar_own"])
    if len(so):
        pprev = [float(P[e][int(t) - 2]) for e, t in zip(so.episode, so.tstar_own)]
        pat = [float(P[e][int(t) - 1]) for e, t in zip(so.episode, so.tstar_own)]
        summary["P_drop_success_own"] = {"P_prev_mean": float(np.mean(pprev)), "P_tstar_mean": float(np.mean(pat)),
                                         "drop_mean": float(np.mean(pprev) - np.mean(pat))}
    json.dump(summary, open(out / "tstar_summary.json", "w"), indent=1, ensure_ascii=False, default=str)

    draw(curve, dataset, T, fig_path)

    # 콘솔 요약
    log("1. probe 정확도 (seed 평균)")
    print(acc[["target", "auc_mean", "acc_mean", "recall_success_mean", "recall_failure_mean", "n_failure"]].round(3).to_string(index=False))
    log(f"2. t*: 실패 {len(F)}/{int((ep.status == 0).sum())} 에 낙폭 있음, 분포 {summary['tstar_hist_failure']}, "
        f"P {F.P_prev.mean():.3f} → {F.P_tstar.mean():.3f}; seed 일치 {agree}")
    log("3. [주] 실패 안에서 t* 전이 vs 나머지 전이 (Wilcoxon on at − base; r > 0 이면 t* 전이가 큼). z_ = 위치별 표준화. success_pseudo 는 대조")
    print(wt[["metric", "group", "n", "at_mean", "base_mean", "e_median", "frac_pos", "r", "p_two", "stars"]].round(3).to_string(index=False))
    log("4. [보조] t* 자리에서 실패 vs 성공(가짜 t*), MWU (r > 0 이면 실패가 큼). z_ = 위치별 표준화")
    print(atb[["metric", "n_f", "n_s", "mean_f", "mean_s", "r", "p_two", "stars"]].round(3).to_string(index=False))
    log("   τ 정렬 euclid 곡선 (실패 / 성공)")
    print(curve[curve.status == "failure"][["tau", "d_mean", "n_d", "r", "p_two", "cohen_d", "stars"]].round(3).to_string(index=False))
    print(curve[curve.status == "success"][["tau", "d_mean", "n_d"]].round(3).to_string(index=False))
    log("   t* 앞/뒤 구간 (실패 vs 성공 가짜 t*): L, 순변위 normD, tortuosity = L/normD, 평균 꺾임각")
    print(pp[["metric", "n_f", "n_s", "mean_f", "mean_s", "r", "p_two", "stars"]].round(3).to_string(index=False))
    log("   모형 (y=success, x=log_euclid) — 보조")
    if len(coef):
        print(coef[["model", "coef", "se", "p", "OR", "OR_per_sd", "n_obs", "n_episodes", "stars"]].round(4).to_string(index=False))
    log(f"   방향 비교 vs 3.5: {direction}")
    log(f"저장 → {out}, 그림 {fig_path} ({summary['elapsed_s']} s)")
    return curve.assign(dataset=dataset, T=T), summary, coef


def by_T_row(T: int, summary: dict, coef: pd.DataFrame, curve: pd.DataFrame) -> dict:
    z = curve[(curve.status == "failure") & (curve.tau == 0)].iloc[0]
    w = summary["within"]["failure"] or {}
    d = summary["direction_vs_3_5"]
    def c(model, col):
        r = coef[coef.model == model]
        return float(r[col].iloc[0]) if len(r) else np.nan
    return {"T": T, "n_success": summary["n_success_test"], "n_failure": summary["n_failure_test"],
            "n_failure_tstar": summary["n_failure_with_tstar"], "mode_tstar": d["mode_tstar"],
            "tau0_mean_f": z["d_mean"], "tau0_mean_s": float(curve[(curve.status == "success") & (curve.tau == 0)]["d_mean"].iloc[0]),
            "tau0_r": z["r"], "tau0_p": z["p_two"], "tau0_stars": z["stars"],
            "within_fail_r": w.get("rank_biserial", np.nan), "within_fail_p": w.get("p_two_sided", np.nan), "within_fail_stars": w.get("stars", ""),
            "within_share_r": (summary["within"].get("failure_share") or {}).get("rank_biserial", np.nan),
            "within_share_stars": (summary["within"].get("failure_share") or {}).get("stars", ""),
            "within_z_r": (summary["within"].get("failure_z_euclid") or {}).get("rank_biserial", np.nan),
            "within_z_stars": (summary["within"].get("failure_z_euclid") or {}).get("stars", ""),
            "within_z_ctrl_r": (summary["within"].get("success_pseudo_z_euclid") or {}).get("rank_biserial", np.nan),
            "abs_pos": d["abs_pos"], "abs_r": d["abs_r"], "abs_stars": d["abs_stars"], "direction_agree": d["agree"],
            "logit_tau0_coef": c("logit_tau0", "coef"), "logit_tau0_p": c("logit_tau0", "p"),
            "logit_tau0_stars": coef[coef.model == "logit_tau0"]["stars"].iloc[0] if (coef.model == "logit_tau0").any() else "",
            "gee_coef": c("gee_window", "coef"), "gee_OR": c("gee_window", "OR"), "gee_p": c("gee_window", "p"),
            "gee_stars": coef[coef.model == "gee_window"]["stars"].iloc[0] if (coef.model == "gee_window").any() else ""}


def run_each_T(dataset: str, a) -> pd.DataFrame | None:
    """--T each: 실패 ≥ --min-fail 인 T 마다 run_dataset 를 돌리고 by_T.csv + 나란한 그림을 만든다."""
    base = a.out or TRANSITION_OUTPUT / dataset / "tstar"
    long = pd.read_parquet(TRANSITION_OUTPUT / dataset / "table_long.parquet", columns=["episode", "status", "is_test", "T"])
    ep = long[long.is_test == 1].drop_duplicates("episode")
    cnt = ep.groupby("T")["status"].agg(n_fail=lambda s: int((s == 0).sum()), n_succ=lambda s: int((s == 1).sum()))
    Ts = [int(t) for t, r in cnt.iterrows() if r.n_fail >= a.min_fail]
    skipped = {int(t): int(r.n_fail) for t, r in cnt.iterrows() if r.n_fail < a.min_fail}
    print(f"[{dataset}] --T each: T={Ts} (실패 ≥ {a.min_fail}), 제외 {skipped}")
    rows, curves = [], []
    for T in Ts:
        curve, summ, coef = run_dataset(dataset, a, np.random.default_rng(a.seed), T=T, out=base / f"T{T}",
                                         fig_path=TRANSITION_OUT / dataset / f"tstar_aligned_T{T}.png")
        if curve is None:
            continue
        rows.append(by_T_row(T, summ, coef, curve))
        curves.append(curve)
    if not rows:
        return None
    df = pd.DataFrame(rows)
    base.mkdir(parents=True, exist_ok=True)
    df.to_csv(base / "by_T.csv", index=False)
    json.dump({"dataset": dataset, "min_fail": a.min_fail, "T_used": Ts, "T_skipped_n_fail": skipped,
               "created": datetime.now().isoformat(timespec="seconds")}, open(base / "by_T_meta.json", "w"), indent=1)
    fig, axes = plt.subplots(1, len(curves), figsize=(4.2 * len(curves), 3.6), sharex=True)
    for ax, c in zip(np.atleast_1d(axes), curves):
        draw_panel(ax, c, f"{DATASET_NAME.get(dataset, dataset)} T={c['T'].iloc[0]}  (fail n={int(c[(c.status == 'failure') & (c.tau == 0)]['n_d'].iloc[0])})")
    np.atleast_1d(axes)[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    p = TRANSITION_OUT / dataset / "tstar_aligned_by_T.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"\n[{dataset}] T 별 요약 → {base / 'by_T.csv'}, 그림 {p}")
    print(df[["T", "n_failure", "n_failure_tstar", "mode_tstar", "tau0_mean_f", "tau0_mean_s", "tau0_r", "tau0_p", "tau0_stars",
              "within_fail_r", "within_fail_stars", "within_z_r", "within_z_stars", "within_z_ctrl_r", "abs_pos", "abs_r", "abs_stars", "gee_OR", "gee_stars"]].round(3).to_string(index=False))
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", nargs="+", required=True, choices=list(DEFAULT_PRED))
    ap.add_argument("--T", default=None, help="고정할 T (기본 DEFAULT_T), all (T 섞음), each (T 마다 따로 + by_T.csv)")
    ap.add_argument("--min-fail", type=int, default=20, help="--T each 에서 실패 에피소드 수가 이보다 적은 T 는 건너뜀")
    ap.add_argument("--pred-root", type=Path, default=None, help="predict/output 위치 (기본: cot/ → namung_cot/ 순으로 탐색)")
    ap.add_argument("--out", type=Path, default=None, help="데이터셋 하나일 때만 (기본 metric/transition/output/<dataset>/tstar/)")
    ap.add_argument("--seed", type=int, default=0, help="성공 가짜 t* 추출 난수")
    ap.add_argument("--glmm", action="store_true", help="Bayesian GLMM (1|tau) 도 적합 (참고용: 에피소드 반복을 무시해 SE 과소)")
    ap.add_argument("--no-cache", action="store_true", help="벡터 캐시를 읽지 않음 (normD_pre/post, tort_pre/post 생략)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.T is not None and a.T not in ("all", "each"):
        a.T = int(a.T)
    if a.out and len(a.dataset) > 1:
        raise SystemExit("--out 은 데이터셋 하나일 때만")

    if a.T == "each":
        for ds in a.dataset:
            run_each_T(ds, a)
        return
    curves = []
    for ds in a.dataset:
        c, _, _ = run_dataset(ds, a, np.random.default_rng(a.seed))
        if c is not None:
            curves.append(c)
    if len(curves) > 1:
        fig, axes = plt.subplots(1, len(curves), figsize=(4.2 * len(curves), 3.6), sharex=True)
        for ax, c in zip(np.atleast_1d(axes), curves):
            draw_panel(ax, c, f"{DATASET_NAME.get(c.dataset.iloc[0], c.dataset.iloc[0])} (T={c['T'].iloc[0]})")
        axes[0].legend(fontsize=8, frameon=False)
        fig.tight_layout()
        p = TRANSITION_OUT / "tstar_aligned_all.png"
        fig.savefig(p, dpi=200)
        plt.close(fig)
        print(f"saved → {p}")


if __name__ == "__main__":
    main()
