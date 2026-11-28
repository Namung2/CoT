#!/usr/bin/env python
"""transition/ 항목 2·4 검정: 에피소드 요약량의 성공·실패 비교 (T 층화 permutation + rank-biserial + 분포 비교).
입력은 table.py 산출물(table_wide.parquet, meta.json) 뿐이다. 캐시를 읽지 않는다 (캐시 로더 import 금지).

(a) 확실한 것 / 막힌 것
    확실: 위치별 인접 거리(KSC 그림 4) 와 프로브로 성공·실패가 갈린다. 막힘: 에피소드 전체의 이동량·방향·굴곡이 다른지는 모른다.
(b) 이 스크립트가 답하는 질문 (교수님 항목 2·4)
    항목 2: 총 이동량 L, 합벡터 크기 normD 가 성공·실패에서 다른가.
    항목 4: 꺾임각 (mean_theta, sum_theta), 굴곡도 tortuosity, 꺾임 수 bend 가 다른가.
    각각 raw 와 delta(실측 − 스텝 순서 셔플) 두 종류 → 6 지표 × 2 = 12 검정 (× --subset).
(c) 직접 비교 설계
    같은 표의 성공·실패 두 표본을 바로 비교한다 (two-sample). GSM 은 T 가 status 와 얽혀 있어 (실패가 긴 T 에 몰림) 모든 검정을 T 로 층화한다.
    BabyAI 는 T=5 단일층이라 같은 코드가 자연히 비층화가 된다 (데이터셋별 분기 없음).

입력
    <TRANSITION_OUTPUT>/<dataset>/table_wide.parquet, meta.json   (table.py)
    --subset all  : 전부.   --subset test : is_test == 1 (프로브 test split) 만.   여러 개 주면 CSV 의 subset 열로 구분.
    T < 3 인 에피소드는 theta 가 없어 mean_theta·sum_theta·bend (와 그 delta) 를 NaN 으로 둔다 (표의 bend=0 은 빈 합이라 비교 대상이 아님).

정의 (지표 x, status 1 성공 / 0 실패)
    층             T (스텝 수). 층 T 의 에피소드 수 n_T = n_s,T + n_f,T. 실패 n_f,T < --min-fail (기본 20) 인 층과
                   x 가 전부 NaN 인 층은 제외하고 meta.json 에 기록한다. w_T = n_T / Σ_{사용 층} n_T.
    S              = Σ_T w_T (mean_{s,T} − mean_{f,T})                 층화 평균 차. S > 0 이면 성공이 크다.
    p_perm         층 안에서만 status 라벨을 섞어 S 를 --n-perm (기본 2000) 회 다시 계산, 양측 p = (1 + #{|S*| ≥ |S|}) / (n_perm + 1).
    r              = Σ_T w_T r_T,  r_T = 층 T 의 rank-biserial (common.mwu: r > 0 이면 실패가 크다 — S 와 부호 반대임에 주의).
    r_lo, r_hi     에피소드 재표집 부트스트랩 95 % CI (--n-boot, 기본 1000): 각 층 안에서 실패·성공을 따로 복원추출해 r_T 를
                   순위(midrank) 로 다시 계산하고 w_T 로 가중. 점추정 r 은 common.mwu 로, 부트스트랩은 같은 식의 벡터화 구현으로 계산한다.
    유의           p_perm < common.SIG_P and |r| ≥ common.SIG_R  → sig 열.
    분포 비교      (subset 전체, 층화 없음) status 별 q10/q25/q50/q75/q90, IQR;  분산비 var_f / var_s (ddof 1) 와 부트스트랩 95 % CI;
                   실패 n ≥ 100 인 층만 층별 KS 통계량·p (ks_by_T, JSON 문자열). 작은 층은 생략.
    위치 참고치    euclid_S{k} (전이 k→k+1) 마다 pooled common.mwu 의 r·양측 p (KSC 그림 4 재현). 층화하지 않는다 (KSC 와 같은 조건).
                   KSC 재현 검사: KSC distance_bar 는 프로브 test split 만 썼으므로 subset=test 의 위치별 euclid r 을
                   metric/pointwise/figures/<dataset>/distance_bar.csv (동결 산출물) 의 rank_biserial 과 비교, KSC_TOL(0.01) 넘게 다르면 멈춘다.
                   (KSC 값: plan S3→S4 +0.123, gsmplus S2→S3 −0.155 · S3→S4 −0.189. cos 쪽은 −0.134 · −0.166.) 파일이 없는 데이터셋은 건너뛴다.
    비층화 p       층이 둘 이상인 데이터셋은 층 하나로 묶은 permutation p 도 콘솔·meta.json 에 찍는다 (보고용, CSV 에 넣지 않음).

산출물 (--out, 기본 metric/transition/output/<dataset>/stats/)   ※ stats.csv 가 있으면 --force 없이는 중단
    stats.csv      dataset, subset, item, metric, kind(raw|delta), n_s, n_f, strata_used, strata_dropped, S, r, r_lo, r_hi, p_perm, sig,
                   var_ratio, var_ratio_lo, var_ratio_hi, q10_s..q90_s, iqr_s, q10_f..q90_f, iqr_f, ks_by_T
    position.csv   dataset, subset, position(S{k}→S{k+1}), n_s, n_f, mean_s, mean_f, r, p
    meta.json      입력 표 경로·생성 시각, n_perm, n_boot, min_fail, seed, shuffle_labels, subset 별 층 n_s/n_f 와 제외 층(지표별),
                   비층화 p, KSC 재현 검사 결과, created, elapsed_s
    그림 (metric/transition/figures/<dataset>/)  stats_item2.png, stats_item4.png (raw), stats_item2_delta.png, stats_item4_delta.png
                   패널 = 지표, status 별 violin + q10/25/50/75/90 선, 제목에 r [CI], p. 색 common.COLOR. 첫 --subset 으로 그린다.
                   y 축은 표시만 전체 q0.5–q99.5 로 자른다 (violin 자체는 전체 데이터).
    --shuffle-labels 는 status 를 전역으로 섞은 뒤 같은 절차를 돌린다 (p 가 균등분포 근처인지 점검). 산출물은 stats/shuffle_check_seed<seed>/ 에, 그림 없음.

Usage (레포 루트, cot_llm313. CPU, 데이터셋당 수 분)
    python metric/transition/stats.py --dataset plan decompose gsmplus gsm8k --subset all test
    python metric/transition/stats.py --dataset gsmplus --subset all --force
    python metric/transition/stats.py --dataset plan gsmplus --shuffle-labels --seed 1        # 점검: p<0.05 비율이 5 % 근처여야 한다
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import (TRANSITION_OUT, TRANSITION_OUTPUT, DATASET_NAME, COLOR, SIG_P, SIG_R,   # noqa: E402
                    mwu, stratify_by_T, set_seed)

ITEMS = {"item2": ("L", "normD"), "item4": ("mean_theta", "sum_theta", "tortuosity", "bend")}
NEEDS_T3 = {"mean_theta", "sum_theta", "bend"}                # theta 가 있어야 정의되는 지표 (T ≥ 3)
KINDS = {"raw": "", "delta": "_delta"}
QS = (10, 25, 50, 75, 90)
KS_MIN_FAIL = 100
KSC_BAR = Path(__file__).resolve().parents[1] / "pointwise" / "figures" / "{dataset}" / "distance_bar.csv"   # KSC 그림 4 (동결 산출물)
KSC_TOL = 0.01
CHUNK = 250


# ---------------------------------------------------------------- 순위 통계 (벡터화; common.mwu 의 rank_biserial 과 같은 식)

def rank_biserial_batch(F: np.ndarray, S: np.ndarray) -> np.ndarray:
    """F (B, n_f), S (B, n_s) → r (B,) = 2·U/(n_f n_s) − 1, U = Σ midrank(F) − n_f(n_f+1)/2. r > 0 이면 F 가 크다."""
    nf, ns = F.shape[1], S.shape[1]
    R = sps.rankdata(np.concatenate([F, S], axis=1), axis=1)
    U = R[:, :nf].sum(1) - nf * (nf + 1) / 2
    return 2 * U / (nf * ns) - 1


# ---------------------------------------------------------------- 층 선택

def select_strata(x: np.ndarray, status: np.ndarray, T: np.ndarray, min_fail: int):
    """유효(x 유한) 에피소드만으로 층을 만들고, 실패 n < min_fail 이거나 비어 있는 층은 뺀다. → (used {T: idx}, dropped {T: 사유})"""
    ok = np.isfinite(x)
    used, dropped = {}, {}
    for t, idx in stratify_by_T(T, T).items():
        idx = idx[ok[idx]]
        nf, ns = int((status[idx] == 0).sum()), int((status[idx] == 1).sum())
        if len(idx) == 0:
            dropped[t] = "all NaN"
        elif nf < min_fail:
            dropped[t] = f"n_fail={nf}<{min_fail}"
        elif ns < 3:
            dropped[t] = f"n_succ={ns}<3"
        else:
            used[t] = idx
    return used, dropped


def weights(strata: dict) -> dict:
    tot = sum(len(i) for i in strata.values())
    return {t: len(i) / tot for t, i in strata.items()}


# ---------------------------------------------------------------- 층화 통계량 · permutation · 부트스트랩

def strat_mean_diff(x, status, strata) -> float:
    w = weights(strata)
    return float(sum(w[t] * (x[i][status[i] == 1].mean() - x[i][status[i] == 0].mean()) for t, i in strata.items()))


def perm_p(x, status, strata, n_perm: int, rng: np.random.Generator) -> tuple[float, float]:
    """층 안에서 라벨을 섞은 S 의 영분포 → (S_obs, 양측 p). 섞기 = 층 안에서 n_s,T 개를 무작위로 성공으로 고르기."""
    obs = strat_mean_diff(x, status, strata)
    w = weights(strata)
    S_perm = np.zeros(n_perm)
    for t, i in strata.items():
        xt = x[i]; ns = int((status[i] == 1).sum()); nf = len(i) - ns; tot = xt.sum()
        for c0 in range(0, n_perm, CHUNK):
            B = min(CHUNK, n_perm - c0)
            pick = rng.random((B, len(i))).argsort(axis=1)[:, :ns]
            ssum = xt[pick].sum(1)
            S_perm[c0:c0 + B] += w[t] * (ssum / ns - (tot - ssum) / nf)
    p = (1 + int((np.abs(S_perm) >= abs(obs) - 1e-12).sum())) / (n_perm + 1)
    return obs, float(p)


def strat_r(x, status, strata) -> float:
    """w_T 가중 rank-biserial (점추정은 common.mwu)."""
    w = weights(strata)
    return float(sum(w[t] * mwu(x[i][status[i] == 0], x[i][status[i] == 1])["rank_biserial"] for t, i in strata.items()))


def boot_r(x, status, strata, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    """층 안에서 실패·성공을 따로 복원추출 → r_T 재계산 → w_T 가중. 95 % percentile CI."""
    w = weights(strata)
    acc = np.zeros(n_boot)
    for t, i in strata.items():
        f, s = x[i][status[i] == 0], x[i][status[i] == 1]
        for c0 in range(0, n_boot, CHUNK):
            B = min(CHUNK, n_boot - c0)
            F = f[rng.integers(0, len(f), (B, len(f)))]
            Sm = s[rng.integers(0, len(s), (B, len(s)))]
            acc[c0:c0 + B] += w[t] * rank_biserial_batch(F, Sm)
    lo, hi = np.percentile(acc, [2.5, 97.5])
    return float(lo), float(hi)


def var_ratio_ci(f, s, n_boot: int, rng: np.random.Generator):
    """var_f / var_s 와 부트스트랩 95 % CI (실패·성공 따로 복원추출)."""
    vr = float(f.var(ddof=1) / s.var(ddof=1))
    acc = np.zeros(n_boot)
    for c0 in range(0, n_boot, CHUNK):
        B = min(CHUNK, n_boot - c0)
        F = f[rng.integers(0, len(f), (B, len(f)))]; Sm = s[rng.integers(0, len(s), (B, len(s)))]
        acc[c0:c0 + B] = F.var(axis=1, ddof=1) / Sm.var(axis=1, ddof=1)
    lo, hi = np.percentile(acc, [2.5, 97.5])
    return vr, float(lo), float(hi)


def ks_by_T(x, status, T) -> dict:
    out = {}
    for t, idx in stratify_by_T(T, T).items():
        idx = idx[np.isfinite(x[idx])]
        f, s = x[idx][status[idx] == 0], x[idx][status[idx] == 1]
        if len(f) >= KS_MIN_FAIL and len(s) >= KS_MIN_FAIL:
            r = sps.ks_2samp(f, s)
            out[str(t)] = {"D": round(float(r.statistic), 4), "p": float(r.pvalue), "n_f": int(len(f)), "n_s": int(len(s))}
    return out


# ---------------------------------------------------------------- 한 지표

def one_metric(df: pd.DataFrame, col: str, base: str, min_fail: int, n_perm: int, n_boot: int, rng) -> tuple[dict, dict]:
    x = df[col].to_numpy(float).copy()
    if base in NEEDS_T3:
        x[df["T"].to_numpy() < 3] = np.nan
    status, T = df["status"].to_numpy(int), df["T"].to_numpy(int)
    used, dropped = select_strata(x, status, T, min_fail)
    if not used:
        raise SystemExit(f"{col}: 사용 가능한 층이 없다 {dropped}")
    S_obs, p = perm_p(x, status, used, n_perm, rng)
    r = strat_r(x, status, used)
    r_lo, r_hi = boot_r(x, status, used, n_boot, rng)
    ok = np.isfinite(x)
    f, s = x[ok & (status == 0)], x[ok & (status == 1)]
    vr, vr_lo, vr_hi = var_ratio_ci(f, s, n_boot, rng)
    qs_s, qs_f = np.percentile(s, QS), np.percentile(f, QS)
    row = dict(n_s=int(len(s)), n_f=int(len(f)),
               strata_used=",".join(map(str, used)), strata_dropped=",".join(f"{t}:{v}" for t, v in dropped.items()),
               S=S_obs, r=r, r_lo=r_lo, r_hi=r_hi, p_perm=p, sig=bool(p < SIG_P and abs(r) >= SIG_R),
               var_ratio=vr, var_ratio_lo=vr_lo, var_ratio_hi=vr_hi)
    row.update({f"q{q}_s": v for q, v in zip(QS, qs_s)}); row["iqr_s"] = float(qs_s[3] - qs_s[1])
    row.update({f"q{q}_f": v for q, v in zip(QS, qs_f)}); row["iqr_f"] = float(qs_f[3] - qs_f[1])
    row["ks_by_T"] = json.dumps(ks_by_T(x, status, T))
    extra = {"dropped": dropped}
    if len(used) > 1:                                              # 비층화 p (보고용)
        pooled = {0: np.concatenate(list(used.values()))}
        extra["p_unstrat"] = perm_p(x, status, pooled, n_perm, rng)[1]
        extra["r_unstrat"] = float(mwu(f, s)["rank_biserial"])
    return row, extra


# ---------------------------------------------------------------- 위치 참고치

def position_table(df: pd.DataFrame, dataset: str, subset: str) -> pd.DataFrame:
    rows = []
    cols = sorted((c for c in df.columns if c.startswith("euclid_S")), key=lambda c: int(c.split("_S")[1]))
    for c in cols:
        k = int(c.split("_S")[1])
        m = mwu(df.loc[df.status == 0, c], df.loc[df.status == 1, c])
        rows.append(dict(dataset=dataset, subset=subset, position=f"S{k}→S{k + 1}", n_s=m["n_s"], n_f=m["n_f"],
                         mean_s=m["mean_s"], mean_f=m["mean_f"], r=m["rank_biserial"], p=m["p_two_sided"]))
    return pd.DataFrame(rows)


def ksc_check(pos_test: pd.DataFrame, dataset: str) -> dict:
    """subset=test 의 위치별 euclid r 을 KSC distance_bar.csv (euclid 행) 와 비교. 파일 없으면 {}."""
    path = Path(str(KSC_BAR).format(dataset=dataset))
    if not path.exists():
        return {}
    ref = pd.read_csv(path); ref = ref[ref.metric == "euclid"]
    out = {}
    for _, row in ref.iterrows():
        r = float(pos_test.loc[pos_test.position == row["short"], "r"].iloc[0])
        out[row["short"]] = {"r": round(r, 4), "ksc": round(float(row["rank_biserial"]), 4), "ok": bool(abs(r - row["rank_biserial"]) <= KSC_TOL)}
    return out


# ---------------------------------------------------------------- 그림

def draw(df: pd.DataFrame, rows: list[dict], metrics: tuple, kind: str, path: Path, title: str):
    n = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 3.8))
    axes = np.atleast_1d(axes)
    for ax, base, row in zip(axes, metrics, rows):
        col = base + KINDS[kind]
        x = df[col].to_numpy(float).copy()
        if base in NEEDS_T3:
            x[df["T"].to_numpy() < 3] = np.nan
        data = [x[(df.status == st) & np.isfinite(x)] for st in (1, 0)]
        vp = ax.violinplot(data, positions=[0, 1], showextrema=False, widths=0.8)
        for body, st in zip(vp["bodies"], ("success", "failure")):
            body.set_facecolor(COLOR[st]); body.set_edgecolor(COLOR[st]); body.set_alpha(0.45)
        for pos_, d, st in zip((0, 1), data, ("success", "failure")):
            for q, lw in zip(QS, (0.6, 1.0, 1.8, 1.0, 0.6)):
                v = np.percentile(d, q)
                ax.hlines(v, pos_ - 0.22, pos_ + 0.22, color=COLOR[st], lw=lw)
        allv = np.concatenate(data)
        ax.set_ylim(np.percentile(allv, 0.5), np.percentile(allv, 99.5))
        ax.set_xticks([0, 1]); ax.set_xticklabels([f"success\nn={len(data[0])}", f"failure\nn={len(data[1])}"])
        ax.set_title(f"{col}\nr={row['r']:+.3f} [{row['r_lo']:+.3f}, {row['r_hi']:+.3f}]  p={row['p_perm']:.3g}"
                     + ("  *" if row["sig"] else ""), fontsize=9)
        ax.grid(axis="y", alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- main

def run_dataset(dataset: str, a, rng) -> None:
    t0 = time.time()
    tdir = TRANSITION_OUTPUT / dataset
    wide = pd.read_parquet(tdir / "table_wide.parquet")
    tmeta = json.load(open(tdir / "meta.json"))
    out = (a.out or TRANSITION_OUTPUT) / dataset / "stats"
    if a.shuffle_labels:
        out = out / f"shuffle_check_seed{a.seed}"
    if (out / "stats.csv").exists() and not a.force:
        raise SystemExit(f"{out}/stats.csv 가 이미 있다 — --force 로 덮어쓴다")
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = (a.out / dataset / "stats") if a.out else TRANSITION_OUT / dataset
    if a.shuffle_labels:
        wide = wide.assign(status=rng.permutation(wide["status"].to_numpy()))
        print(f"[{dataset}] --shuffle-labels: status 를 전역으로 섞었다")

    chk = {}
    if not a.shuffle_labels:                                       # KSC 그림 4 재현 (test split, euclid) — 다르면 멈춘다
        chk = ksc_check(position_table(wide[wide.is_test == 1].reset_index(drop=True), dataset, "test"), dataset)
        for k, v in chk.items():
            print(f"[{dataset}] KSC check {k}: r={v['r']:+.4f} (KSC {v['ksc']:+.4f}) {'OK' if v['ok'] else 'DIFF'}")
        if chk and not all(v["ok"] for v in chk.values()):
            raise SystemExit(f"[{dataset}] KSC 그림 4 r 재현 실패 — 멈춘다: {chk}")

    stat_rows, pos_rows, meta_sub = [], [], {}
    for subset in a.subset:
        df = wide if subset == "all" else wide[wide.is_test == 1]
        df = df.reset_index(drop=True)
        strata_n = {int(t): {"n_s": int(((df["T"] == t) & (df.status == 1)).sum()),
                             "n_f": int(((df["T"] == t) & (df.status == 0)).sum())} for t in sorted(df["T"].unique())}
        print(f"[{dataset}/{subset}] n={len(df)} (success {int(df.status.sum())} / failure {int((df.status == 0).sum())})  strata {strata_n}")

        pos_rows.append(position_table(df, dataset, subset))

        dropped, unstrat = {}, {}
        for item, metrics in ITEMS.items():
            for kind, suf in KINDS.items():
                for base in metrics:
                    col = base + suf
                    row, extra = one_metric(df, col, base, a.min_fail, a.n_perm, a.n_boot, rng)
                    stat_rows.append(dict(dataset=dataset, subset=subset, item=item, metric=base, kind=kind, **row))
                    if extra["dropped"]:
                        dropped[col] = {str(t): v for t, v in extra["dropped"].items()}
                    if "p_unstrat" in extra:
                        unstrat[col] = {"p_strat": row["p_perm"], "p_unstrat": extra["p_unstrat"],
                                        "r_strat": round(row["r"], 4), "r_unstrat": round(extra["r_unstrat"], 4)}
                    print(f"  {col:<20} n_s={row['n_s']:>5} n_f={row['n_f']:>5} S={row['S']:+9.3f} r={row['r']:+.3f} "
                          f"[{row['r_lo']:+.3f},{row['r_hi']:+.3f}] p={row['p_perm']:.4f}{' *' if row['sig'] else ''}"
                          + (f"   (unstrat p={extra['p_unstrat']:.4f} r={extra['r_unstrat']:+.3f})" if "p_unstrat" in extra else "")
                          + (f"   dropped {extra['dropped']}" if extra["dropped"] else ""))
        meta_sub[subset] = dict(n=len(df), strata=strata_n, dropped=dropped, unstratified=unstrat)

    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(out / "stats.csv", index=False)
    pd.concat(pos_rows).to_csv(out / "position.csv", index=False)

    if not a.shuffle_labels:
        fig_dir.mkdir(parents=True, exist_ok=True)
        sub0 = a.subset[0]
        df0 = (wide if sub0 == "all" else wide[wide.is_test == 1]).reset_index(drop=True)
        for item, metrics in ITEMS.items():
            for kind in KINDS:
                rows = [stat_df[(stat_df.subset == sub0) & (stat_df.item == item) & (stat_df.kind == kind) & (stat_df.metric == m)].iloc[0].to_dict()
                        for m in metrics]
                name = f"stats_{item}{'' if kind == 'raw' else '_delta'}.png"
                draw(df0, rows, metrics, kind, fig_dir / name,
                     f"{DATASET_NAME[dataset]} · {item} {kind} · subset={sub0} · T-stratified perm p, rank-biserial r (>0: failure larger)")

    meta = dict(dataset=dataset, table=str(tdir / "table_wide.parquet"), table_created=tmeta.get("created"),
                subsets=meta_sub, n_perm=a.n_perm, n_boot=a.n_boot, min_fail=a.min_fail, seed=a.seed,
                shuffle_labels=a.shuffle_labels, sig_rule=f"p<{SIG_P} and |r|>={SIG_R}", ksc_check=chk,
                created=datetime.now().isoformat(timespec="seconds"), elapsed_s=round(time.time() - t0, 1))
    json.dump(meta, open(out / "meta.json", "w"), indent=1, ensure_ascii=False)
    print(f"[{dataset}] saved → {out}/  ({len(stat_df)} rows)  {meta['elapsed_s']}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", nargs="+", required=True, choices=list(DATASET_NAME))
    ap.add_argument("--subset", nargs="+", default=["all"], choices=["all", "test"])
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--min-fail", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-labels", action="store_true", help="점검용: status 를 섞고 돌린다 (p 균등분포 확인). 산출물은 stats/shuffle_check_seed<seed>/")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="산출물 루트 (기본 metric/transition/output; <dataset>/stats/ 가 붙는다)")
    a = ap.parse_args()
    rng = set_seed(a.seed)
    for ds in a.dataset:
        run_dataset(ds, a, rng)


if __name__ == "__main__":
    main()
