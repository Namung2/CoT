"""Δv(i→j) = v_j − v_i (v_k = 구간 k 마지막 토큰, q=100) 를 성공 Δv 로 fit 한 PCA 2축에 그린다: 에피소드 overlay 와 성공/실패 평균 arrow 세 장 (전체 / 인접 / 1 출발).

입력  --cache  inference/pct_cache.py 캐시 폴더 (latent/pct_vectors/<task>/<level>). 여러 개 가능 (GSM8K: test + train).
      common.load_last_vectors 로 q=100 (구간 마지막 토큰) 벡터만 fp32 로 읽는다. answer 구간은 기본 제외 (--with-answer).
      pad 캐시(GSM8K/GSM-Plus) 의 빈 스텝(NaN) 은 쌍 단위로 처리한다: 쌍 (i→j) 는 두 스텝이 다 있는 에피소드만 쓰고, 없는 쌍은 P 가 NaN.
      에피소드는 버리지 않는다 (스텝 수가 달라도 전부 남는다).

쌍    i<j 인 모든 (i, j) — 인접 (1→2, 2→3, …) 과 누적 (1→3, 1→4, 2→4, …) 전부. T 스텝이면 T(T−1)/2 개.
PCA   성공 에피소드의 Δv 전부 (n_succ·n_pairs, d) 를 중심화해 상위 2축 (sklearn randomized). 그림용 평면일 뿐이다.
      투영은 Δv·W 로 평균을 빼지 않는다 → 원점 = 이동 0, 점까지 거리 = 평면 안 이동량.
      (2026-11-09: T²·SPE 이상치 탐지(outlier/candidate/episode csv)는 접근을 버려 코드에서 제거. 그림은 overlay + arrow 세 장.)

출력  metric/transition/figures/<dataset>/
      delta_v_pca.npz               P (n_ep, n_pairs, 2) 전 에피소드·전 쌍 투영좌표, pairs (n_pairs, 2) 0-based 구간 index, trans 라벨,
                                    status, eps, W (2, d), evr, seg_names, arrow_full (n_pairs, 7) 5120차원 arrow 통계 (열 = arrow_full_cols).
                                    --load / --arrow-sub 가 다시 읽는 저장본.
      delta_v_arrow.png             쌍마다 화살표 두 개: 성공 에피소드 Δv 평균 (빨강) 과 실패 Δv 평균 (navy) 을 PCA 2축에 투영해
                                    원점(이동 0) 에서 그 점까지. 쌍 전부 한 장, 화살표 끝에 "1→2" 라벨. 인접 쌍 실선, 누적 쌍 점선.
                                    투영이 선형이라 평균 Δv 의 투영 = 투영좌표 P 의 평균 (쌍이 있는 에피소드만 nanmean).
                                    길이 = 그 쌍에서 평균적으로 얼마나 움직였나 (평면 안), 두 화살표 사이 각도 = 평균 방향 차이.
      delta_v_arrow.csv             위 화살표 표: 쌍, adjacent/cumulative, n_succ, n_fail, 성공/실패 평균 좌표, 길이, 사이 각도(deg) — 여기까지 2D 투영값.
                                    이어서 5120차원 값:
                                      full_angle_deg         성공 평균 Δv 와 실패 평균 Δv 의 d 차원 각도 (2D 각도는 평면 안 성분만이라 결론용은 이것).
                                      {succ,fail}_norm_mean  ‖mean Δv‖ (평균 벡터의 길이: 이 그림이 보는 양),
                                      {succ,fail}_mean_norm  mean ‖Δv‖ (길이들의 평균: KSC 막대가 보는 양),
                                      {succ,fail}_coherence  ‖mean Δv‖ / mean ‖Δv‖ — 1 이면 전부 같은 방향, 0 이면 제각각이라 평균이 상쇄.
      delta_v_arrow_next.png / .csv   같은 그림, 인접 쌍 (1→2, 2→3, …) 만.
      delta_v_arrow_from1.png / .csv  같은 그림, 1 출발 쌍 (1→2, 1→3, …) 만.   (세 장은 arrow 를 그릴 때마다 함께 나온다)
      delta_v_overlay/failure_<seed>.png   실패 에피소드 한 개 = 그림 한 장 (--n-fail 장, 기본 10). navy 점·선.
      delta_v_overlay/success_<seed>.png   성공 에피소드 한 개 = 그림 한 장 (--n-succ 장, 기본 10). 빨강 점·선.
          그림 한 장의 패널 (= 배경 종류):
            a) next      : 1→2, 2→3, … 인접 쌍
            b) from 1    : 1→2, 1→3, 1→4, … (1 기준 누적)
            b-2) from 2  : 2→3, 2→4, …
            b-3) from 3  : …  (쌍이 2개 이상인 기준 구간까지)
          배경 = 그 패널 쌍들의 성공 Δv 전부 (쌍마다 다른 파스텔 색, BG_COLORS). 에피소드 = 같은 쌍들의 Δv 점 + 순서대로 선 + 라벨.

      --dist 를 주면 위 그림은 건너뛰고 성공·실패 Δv 분포를 같은 평면에 겹친 그림만 그린다 (교수님 항목 1, 2026-11-12 추가):
      delta_v_dist_succfit.png      평면 = 위의 성공 Δv PCA (delta_v_pca.npz 를 읽는다. 캐시 불필요).
                                    성공만으로 fit 한 축이라 실패가 다른 방향으로 퍼져 있으면 평면 밖으로 빠져 안 보일 수 있다.
      delta_v_dist_balfit.png       평면 = 인접 Δv 에서 전이마다 성공·실패를 같은 수 (min(n_s, n_f), 비복원, --seed) 로 뽑아 합친 표본의 PCA 2축.
                                    --cache 를 주면 새로 fit 해 delta_v_dist.npz (P, trans, status, eps, W, evr, n_each) 에 저장하고,
                                    --load 면 그 저장본으로 그림만 다시 그린다.
          두 그림 공통: 패널 = 인접 전이 (1→2, 2→3, …) 하나씩, 전 패널이 같은 평면·같은 축 범위 (전체 |좌표| 99% 분위).
          집단마다 2D KDE 의 최고밀도영역 등고선 두 개 (굵은 선 = 그 집단의 50%, 가는 선 = 90% 를 담는 영역) 와 평균점 (큰 점).
          등고선은 집단별로 정규화되므로 성공·실패 표본 수가 달라도 모양이 왜곡되지 않는다. 아래 옅은 점은 두 집단을 같은 수로 뽑은 것.
          투영은 Δv·W (평균 안 뺌) → 원점 = 이동 0.   2축은 d 차원의 일부라 평면에서 겹친다고 전체에서 겹친다는 뜻은 아니다 (축 라벨의 % 참고).

Usage (레포 루트에서)
    python metric/transition/pca_delta_v.py --dataset plan --load --dist                    # succfit 만 (+ delta_v_dist.npz 가 있으면 balfit 도), 캐시 안 읽음
    python metric/transition/pca_delta_v.py --dataset plan --dist --cache latent/pct_vectors/plan/CustomBabyAI-GoToRedBall-Small-4Dists-v0   # balfit 새로 fit + succfit

    python metric/transition/pca_delta_v.py --dataset plan --cache latent/pct_vectors/plan/CustomBabyAI-GoToRedBall-Small-4Dists-v0
    python metric/transition/pca_delta_v.py --dataset decompose --cache latent/pct_vectors/decompose/BabyAI-GoTo-v0
    python metric/transition/pca_delta_v.py --dataset gsm8k --cache latent/pct_vectors/gsm8k/gsm8k-test latent/pct_vectors/gsm8k/gsm8k-train
    python metric/transition/pca_delta_v.py --dataset gsmplus --cache latent/pct_vectors/gsmplus/gsmplus-test

    python metric/transition/pca_delta_v.py --dataset plan --load                           # 저장된 npz 로 그림만 다시 (overlay + arrow)
    python metric/transition/pca_delta_v.py --dataset plan --load --fail-eps 123 456        # 특정 seed 의 실패 에피소드 overlay
    python metric/transition/pca_delta_v.py --dataset plan --load --arrow-only              # arrow 세 장만
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import ROOT, TRANSITION_OUT, DATASET_NAME, COLOR, load_last_vectors, strip_answer, step_mask, make_pairs, pair_valid  # noqa: E402

EP_COLOR = COLOR                                            # overlay 에피소드 점·선 색: success=tab:red, failure=navy (common.COLOR)
ARROW_COLOR = COLOR                                         # arrow 그림 색도 같다
BG_COLORS = ["#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3", "#a6d854", "#ffd92f"]   # 배경 쌍 색 (Set2, 패널 안 순서)


# ---------------------------------------------------------------- 계산

def compute(a):
    t0 = time.time()
    X, eps, status, seg_names, _ = load_last_vectors(a.cache, a.tag)            # (n_ep, n_seg, d) fp32
    print(f"read {time.time() - t0:.0f}s  X {X.shape}")
    X, seg_names = strip_answer(X, seg_names, a.with_answer)
    n_ep, n_seg, d = X.shape
    has = step_mask(X)                                                          # (n_ep, n_seg) 스텝이 있는지
    n_steps = has.sum(1)
    if (n_steps < n_seg).any():
        print("episodes by n_steps:", {int(k): int(v) for k, v in zip(*np.unique(n_steps, return_counts=True))}, "(all kept; pairs with a missing step → NaN)")
    pairs = make_pairs(n_seg)
    short = [s.replace("Step ", "") for s in seg_names]
    trans = [f"{short[i]}→{short[j]}" for i, j in pairs]
    succ = status == 1
    delta = lambda i, j: X[:, j] - X[:, i]                                     # 뒤 − 앞 (n_ep, d); 빈 스텝이 끼면 NaN 행
    valid = pair_valid(has, pairs)                                              # (n_ep, n_pairs) 쌍 (i, j) 가 둘 다 있는지

    Dfit = np.concatenate([delta(i, j)[succ & valid[:, k]] for k, (i, j) in enumerate(pairs)])   # 성공·유효 Δv 전부
    pca = PCA(n_components=2, svd_solver="randomized", random_state=0).fit(Dfit)
    n_fit = len(Dfit); del Dfit
    W = pca.components_.astype(np.float32)                                      # (2, d)
    evr = pca.explained_variance_ratio_
    print(f"PCA fit on {n_fit} success Δv (d={d}); explained var ratio {evr} (sum {evr.sum():.3f})")
    P = np.stack([delta(i, j) @ W.T for i, j in pairs], axis=1)                 # (n_ep, n_pairs, 2) 그림용 (평균 안 뺌); 무효 쌍 NaN

    full = arrow_stats(X, pairs, valid, status)
    np.savez(a.out / "delta_v_pca.npz", P=P, pairs=np.array(pairs), trans=np.array(trans), status=status,
             eps=np.array(eps), W=W, evr=evr, seg_names=np.array(seg_names),
             arrow_full=full, arrow_full_cols=np.array(ARROW_FULL_COLS))
    print(f"saved {a.out / 'delta_v_pca.npz'}  P {P.shape}  ({time.time() - t0:.0f}s)")
    return P, pairs, trans, status, np.array(eps), evr, seg_names, full


ARROW_FULL_COLS = ["full_angle_deg",
                   "succ_norm_mean", "succ_mean_norm", "succ_coherence", "fail_norm_mean", "fail_mean_norm", "fail_coherence"]

def arrow_stats(X, pairs, valid, status):
    """쌍마다 5120차원에서 잰 arrow 통계 → (n_pairs, len(ARROW_FULL_COLS)). 열 순서는 ARROW_FULL_COLS.
    full_angle_deg : 성공 평균 Δv 와 실패 평균 Δv 사이 각도 (d 차원).
    norm_mean      : ‖mean Δv‖ (평균 벡터의 길이),  mean_norm : mean ‖Δv‖ (개별 길이의 평균, KSC 와 같은 양),
    coherence      : norm_mean / mean_norm (1 = 다 같은 방향, 0 = 제각각)."""
    out = np.full((len(pairs), len(ARROW_FULL_COLS)), np.nan)
    succ = status == 1
    for k, (i, j) in enumerate(pairs):
        ok = valid[:, k]
        Ds, Df = (X[succ & ok, j] - X[succ & ok, i]).astype(np.float64), (X[~succ & ok, j] - X[~succ & ok, i]).astype(np.float64)
        if len(Ds) == 0 or len(Df) == 0:
            continue
        ms, mf = Ds.mean(0), Df.mean(0)
        nms, nmf = np.linalg.norm(ms), np.linalg.norm(mf)
        out[k, 0] = np.degrees(np.arccos(np.clip(ms @ mf / (nms * nmf), -1, 1)))
        for c, (D, m, nm) in enumerate(((Ds, ms, nms), (Df, mf, nmf))):
            mn = np.linalg.norm(D, axis=1).mean()
            out[k, 1 + 3 * c: 4 + 3 * c] = nm, mn, nm / mn
        print(f"  arrow {i + 1}->{j + 1}: full angle {out[k, 0]:.1f}°  coherence s/f {out[k, 3]:.3f}/{out[k, 6]:.3f}")
    return out


def axis_style(ax, evr, ylabel=True):
    ax.axhline(0, color="0.85", lw=0.6, zorder=0); ax.axvline(0, color="0.85", lw=0.6, zorder=0)
    ax.set_aspect("equal"); ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel(f"PC1 ({evr[0] * 100:.1f}%)")
    if ylabel: ax.set_ylabel(f"PC2 ({evr[1] * 100:.1f}%)")


def pair_sets(pairs, short):
    """overlay 패널(배경) 묶음. 각 항목 = (이름, 쌍 index 목록).
    a) next: 인접 쌍 k→k+1 전부.  b) from b: 구간 b 기준 누적 b→j (j>b) 전부 — 쌍이 2개 이상인 b 만 (마지막 b 는 인접 하나뿐)."""
    sets = [("next", [k for k, (i, j) in enumerate(pairs) if j == i + 1])]
    for b in range(len(short) - 2):
        sets.append((f"from {short[b]}", [k for k, (i, _) in enumerate(pairs) if i == b]))
    return sets


def overlay_episode(P, sets, trans, status, evr, e, color, title, path):
    """에피소드 e 한 개를 그림 한 장으로: 패널마다 pair_sets 의 쌍 묶음 하나.
    배경 = 그 묶음의 성공 Δv 전부 (패널 안 쌍 순서대로 BG_COLORS 파스텔 색).
    에피소드 = 같은 묶음의 Δv 를 color 점으로 올리고 쌍 순서대로 선으로 잇고 라벨.
    (from b 패널에서 선은 v_b 를 원점으로 본 궤적 v_j − v_b 가 된다.)
    축 범위는 패널마다 성공 99.5% 와 에피소드 점을 모두 담게."""
    succ = status == 1; n = len(sets)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.9), squeeze=False)
    for ax, (name, ks) in zip(axes[0], sets):
        for t, k in enumerate(ks):
            ax.scatter(P[succ, k, 0], P[succ, k, 1], s=3, alpha=0.08, color=BG_COLORS[t], linewidths=0, rasterized=True)
        q = P[e, ks]
        m = np.isfinite(q[:, 0])                                                # 빈 스텝이 낀 쌍은 건너뛴다
        ax.plot(q[m, 0], q[m, 1], "-o", color=color, lw=1.2, ms=5, mec="black", mew=0.5, zorder=5)
        for t, k in enumerate(ks):
            if m[t]:
                ax.annotate(trans[k], q[t], xytext=(4, 4), textcoords="offset points", fontsize=7, color=color, zorder=6)
        lim = max(np.nanpercentile(np.abs(P[succ][:, ks]), 99.5) * 1.05, (np.abs(q[m]).max() if m.any() else 0) * 1.08)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_title(name, fontsize=9)
        axis_style(ax, evr, ylabel=(ax is axes[0, 0]))
        h = [plt.Line2D([], [], color=BG_COLORS[t], marker="o", ls="none", ms=4, label=trans[k]) for t, k in enumerate(ks)]
        ax.legend(handles=h, title="success all", title_fontsize=6, fontsize=6, frameon=False, loc="upper right")
    fig.suptitle(title, fontsize=9, y=1.0)
    fig.tight_layout(); fig.savefig(path, dpi=160, bbox_inches="tight"); plt.close(fig)


def arrow_figure(P, pairs, trans, status, evr, title, path, csv_path=None, full=None):
    """쌍마다 성공 평균 Δv 와 실패 평균 Δv 를 원점에서 출발하는 화살표 두 개로 (쌍 전부 한 장).
    P (n_ep, n_pairs, 2) 는 Δv·W 투영 (평균 안 뺌) 이라 status 별 nanmean 이 곧 평균 Δv 의 투영이다.
    인접 쌍 (k→k+1) 실선, 누적 쌍 점선. 화살표 끝에 쌍 라벨. 표 (csv_path) 에 길이·사이 각도도 쓴다.
    여기 길이·각도는 2D 평면 안 성분. full (n_pairs, len(ARROW_FULL_COLS)) 을 주면 5120차원 값 (arrow_stats) 을 표 뒤에 붙인다."""
    succ = status == 1
    M, N = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                        # 쌍이 하나도 없는 status 는 NaN
        for label, m in (("success", succ), ("failure", ~succ)):
            M[label] = np.nanmean(P[m], axis=0)                                 # (n_pairs, 2)
            N[label] = np.isfinite(P[m, :, 0]).sum(0)
    ms, mf = M["success"], M["failure"]
    ls, lf = np.linalg.norm(ms, axis=1), np.linalg.norm(mf, axis=1)
    cos = (ms * mf).sum(1) / np.where(ls * lf > 0, ls * lf, np.nan)
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    adj = np.array([j == i + 1 for i, j in pairs])

    print(f"\n[arrow] 쌍별 평균 Δv 의 PCA 평면 투영 (len = 원점에서 거리, angle = 성공·실패 평균 사이 각도; 2D 평면 안 값)"
          + ("  | full = 5120차원: angle, ‖mean Δv‖ / mean‖Δv‖ (coh)" if full is not None else ""))
    print(f"{'pair':>8} {'type':>10} {'n_s':>5} {'n_f':>5} | {'succ pc1':>9} {'pc2':>8} {'len':>7} | {'fail pc1':>9} {'pc2':>8} {'len':>7} | {'angle':>6}"
          + (f" || {'angle':>6} | {'s ‖mean‖':>8} {'mean‖‖':>7} {'coh':>5} | {'f ‖mean‖':>8} {'mean‖‖':>7} {'coh':>5}" if full is not None else ""))
    rows = []
    for k, tr in enumerate(trans):
        typ = "adjacent" if adj[k] else "cumulative"
        line = (f"{tr:>8} {typ:>10} {N['success'][k]:>5d} {N['failure'][k]:>5d} | {ms[k, 0]:9.2f} {ms[k, 1]:8.2f} {ls[k]:7.2f} | "
                f"{mf[k, 0]:9.2f} {mf[k, 1]:8.2f} {lf[k]:7.2f} | {ang[k]:6.1f}")
        row = [tr, typ, int(N["success"][k]), int(N["failure"][k]), ms[k, 0], ms[k, 1], ls[k], mf[k, 0], mf[k, 1], lf[k], ang[k]]
        if full is not None:
            fa, sn, sm, sc, fn, fm, fc = full[k]
            line += f" || {fa:6.1f} | {sn:8.2f} {sm:7.2f} {sc:5.3f} | {fn:8.2f} {fm:7.2f} {fc:5.3f}"
            row += list(full[k])
        print(line); rows.append(row)
    if csv_path is not None:
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pair", "type", "n_succ", "n_fail", "succ_pc1", "succ_pc2", "succ_len", "fail_pc1", "fail_pc2", "fail_len", "angle_deg"]
                       + (ARROW_FULL_COLS if full is not None else []))
            w.writerows(rows)
        print(f"saved {csv_path}")

    # 축 범위: 원점과 화살표 끝을 다 담되 (등축), 한쪽으로만 쏠리면 빈 반쪽을 안 그린다. 짧은 축은 긴 축의 35% 이상.
    A = np.concatenate([ms, mf]); A = A[np.isfinite(A).all(1)]
    lo, hi = np.minimum(A.min(0), 0), np.maximum(A.max(0), 0)
    span = hi - lo; pad = 0.10 * span.max()
    lo, hi = lo - pad, hi + pad; span = hi - lo
    for ax_i in range(2):
        if span[ax_i] < 0.35 * span.max():
            c, half = (lo[ax_i] + hi[ax_i]) / 2, 0.35 * span.max() / 2
            lo[ax_i], hi[ax_i] = c - half, c + half
    span = hi - lo
    fig, ax = plt.subplots(figsize=(7.0, 7.0 * span[1] / span[0] + 0.6))
    for k, tr in enumerate(trans):
        for label, tip, dy in (("success", ms[k], 4), ("failure", mf[k], -9)):       # 라벨: 성공 위, 실패 아래
            if not np.isfinite(tip).all():
                continue
            c = ARROW_COLOR[label]
            ax.annotate("", xy=tip, xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=1.5 if adj[k] else 0.9, ls="-" if adj[k] else "--",
                                        shrinkA=0, shrinkB=0, mutation_scale=11, alpha=1.0 if adj[k] else 0.7),
                        zorder=5 if adj[k] else 3)
            ax.annotate(tr, tip, xytext=(3, dy), textcoords="offset points", fontsize=7, color=c,
                        fontweight="bold" if adj[k] else "normal", zorder=6)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    axis_style(ax, evr)
    h = [plt.Line2D([], [], color=ARROW_COLOR["success"], lw=1.5, label="success mean Δv"),
         plt.Line2D([], [], color=ARROW_COLOR["failure"], lw=1.5, label="failure mean Δv"),
         plt.Line2D([], [], color="0.4", lw=1.5, ls="-", label="adjacent (k→k+1)"),
         plt.Line2D([], [], color="0.4", lw=0.9, ls="--", label="cumulative (i→j, j>i+1)")]
    ax.legend(handles=h, fontsize=7, frameon=False, loc="best")
    ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=160, bbox_inches="tight"); plt.close(fig)
    print(f"saved {path}")




ARROW_SETS = {                       # 접미사 → 쌍 선택 규칙 (i, j 는 0-based 구간 index)
    "":       (lambda i, j: True,        "all pairs"),
    "_next":  (lambda i, j: j == i + 1,  "adjacent (k→k+1)"),
    "_from1": (lambda i, j: i == 0,      "from Step 1 (1→j)"),
}


def draw_arrows(P, pairs, trans, status, evr, name, out: Path, full=None):
    """arrow 그림 세 장: delta_v_arrow (전체 쌍), delta_v_arrow_next (인접 쌍만), delta_v_arrow_from1 (1→j 만). csv 도 각각."""
    for sfx, (rule, label) in ARROW_SETS.items():
        keep = [k for k, (i, j) in enumerate(pairs) if rule(i, j)]
        if len(keep) < 1:
            continue
        arrow_figure(P[:, keep], [pairs[k] for k in keep], [trans[k] for k in keep], status, evr,
                     f"{name}: mean Δv per pair — {label} (PCA fit on success Δv)",
                     out / f"delta_v_arrow{sfx}.png", out / f"delta_v_arrow{sfx}.csv",
                     full=None if full is None else full[keep])


# ---------------------------------------------------------------- 성공·실패 Δv 분포 겹쳐 보기 (--dist)

def compute_balanced(a, rng):
    """인접 Δv 에서 전이마다 성공·실패를 같은 수로 뽑아 PCA 2축을 fit 하고, 전 에피소드의 인접 Δv 를 그 평면에 투영한다.
    반환 (P (n_ep, n_adj, 2), trans, status, evr). delta_v_dist.npz 로 저장."""
    t0 = time.time()
    X, eps, status, seg_names, _ = load_last_vectors(a.cache, a.tag)
    X, seg_names = strip_answer(X, seg_names, a.with_answer)
    print(f"read {time.time() - t0:.0f}s  X {X.shape}")
    n_seg = X.shape[1]
    has = step_mask(X); succ = status == 1
    short = [s.replace("Step ", "") for s in seg_names]
    trans = [f"{short[k]}→{short[k + 1]}" for k in range(n_seg - 1)]
    rows, n_each = [], []
    for k in range(n_seg - 1):
        ok = has[:, k] & has[:, k + 1]
        s_idx, f_idx = np.where(succ & ok)[0], np.where(~succ & ok)[0]
        m = min(len(s_idx), len(f_idx)); n_each.append(m)
        for idx in (s_idx, f_idx):
            if m:
                pick = np.sort(rng.choice(idx, m, replace=False))
                rows.append(X[pick, k + 1] - X[pick, k])
    Dfit = np.concatenate(rows)
    pca = PCA(n_components=2, svd_solver="randomized", random_state=0).fit(Dfit)
    W = pca.components_.astype(np.float32); evr = pca.explained_variance_ratio_
    print(f"balanced PCA fit on {len(Dfit)} adjacent Δv (per transition success = failure = {dict(zip(trans, n_each))}); "
          f"explained var ratio {evr} (sum {evr.sum():.3f})")
    del Dfit, rows
    P = np.stack([(X[:, k + 1] - X[:, k]) @ W.T for k in range(n_seg - 1)], axis=1)      # 무효 전이는 NaN
    np.savez(a.out / "delta_v_dist.npz", P=P, trans=np.array(trans), status=status, eps=np.array(eps), W=W, evr=evr,
             n_each=np.array(n_each), seed=a.seed)
    print(f"saved {a.out / 'delta_v_dist.npz'}  P {P.shape}  ({time.time() - t0:.0f}s)")
    return P, trans, status, evr


def hdr_levels(z, probs=(0.5, 0.9)):
    """격자 밀도 z 에서 질량의 probs 를 담는 최고밀도영역의 경계 밀도값."""
    zs = np.sort(z.ravel())[::-1]
    c = np.cumsum(zs); c /= c[-1]
    return [zs[min(np.searchsorted(c, p), len(zs) - 1)] for p in probs]


def dist_figure(P, trans, status, evr, title, path, rng, n_scatter=2000, n_kde=5000, grid=140):
    """P (n_ep, n_adj, 2) 인접 Δv 투영. 패널 = 전이 하나, 성공(빨강)·실패(navy) 를 같은 평면·같은 축 범위에 겹친다.
    집단별 KDE 등고선 (굵은 선 50%, 가는 선 90%) + 평균점. 옅은 점은 두 집단 같은 수 (최대 n_scatter)."""
    succ = status == 1
    labels = ("success", "failure")
    lim = float(np.nanpercentile(np.abs(P), 99)) * 1.05
    g = np.linspace(-lim, lim, grid); gx, gy = np.meshgrid(g, g); G = np.vstack([gx.ravel(), gy.ravel()])
    n = len(trans)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 4.0), squeeze=False, sharex=True, sharey=True)
    print(f"\n[dist] {path.name}: 전이별 평균 좌표 (PC1, PC2)")
    for k, ax in enumerate(axes[0]):
        pts = {}
        for lab, m in zip(labels, (succ, ~succ)):
            q = P[m, k]; pts[lab] = q[np.isfinite(q[:, 0])]
        ns = min(len(pts["success"]), len(pts["failure"]), n_scatter)
        for lab in labels:
            q = pts[lab]
            if ns:
                sub = q[rng.choice(len(q), ns, replace=False)]
                ax.scatter(sub[:, 0], sub[:, 1], s=4, alpha=0.12, color=COLOR[lab], linewidths=0, rasterized=True, zorder=1)
        for lab in labels:
            q = pts[lab]
            if len(q) < 10:
                continue
            qk = q if len(q) <= n_kde else q[rng.choice(len(q), n_kde, replace=False)]
            try:
                z = gaussian_kde(qk.T)(G).reshape(grid, grid)
                l50, l90 = hdr_levels(z)
                if l90 < l50:
                    ax.contour(gx, gy, z, levels=[l90, l50], colors=[COLOR[lab]], linewidths=[0.9, 1.9], zorder=3)
            except np.linalg.LinAlgError:
                print(f"  {trans[k]} {lab}: KDE 실패 (등고선 생략)")
            mu = q.mean(0)
            ax.plot(mu[0], mu[1], "o", ms=7, color=COLOR[lab], mec="white", mew=1.2, zorder=5)
        print(f"  {trans[k]:>5}  " + "  ".join(
            f"{lab} n={len(pts[lab]):>5d} mean=({pts[lab][:, 0].mean():7.2f}, {pts[lab][:, 1].mean():7.2f})" if len(pts[lab]) else f"{lab} n=0"
            for lab in labels))
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_title(f"{trans[k]}\nsuccess n={len(pts['success'])}, failure n={len(pts['failure'])}", fontsize=8)
        axis_style(ax, evr, ylabel=(k == 0))
    h = [plt.Line2D([], [], color=COLOR[lab], lw=1.9, marker="o", mec="white", label=lab) for lab in labels]
    h += [plt.Line2D([], [], color="0.4", lw=1.9, label="50% region"), plt.Line2D([], [], color="0.4", lw=0.9, label="90% region")]
    axes[0, -1].legend(handles=h, fontsize=6, frameon=False, loc="upper right")
    fig.suptitle(title, fontsize=9, y=1.0)
    fig.tight_layout(); fig.savefig(path, dpi=160, bbox_inches="tight"); plt.close(fig)
    print(f"saved {path}")


def draw_dist(a, name):
    """--dist: balfit (캐시로 새로 fit 하거나 저장본) 과 succfit (delta_v_pca.npz) 두 장."""
    rng = np.random.default_rng(a.seed)
    bal = a.out / "delta_v_dist.npz"
    if a.cache:
        P, trans, status, evr = compute_balanced(a, rng)
    elif bal.exists():
        z = np.load(bal); P, trans, status, evr = z["P"], list(z["trans"]), z["status"], z["evr"]
    else:
        P = None
        print(f"{bal} 없음 — balfit 은 --cache 를 줘야 그린다")
    if P is not None:
        dist_figure(P, trans, status, evr, f"{name}: Δv distribution, success vs failure — adjacent transitions "
                    "(PCA fit on balanced success+failure Δv)", a.out / "delta_v_dist_balfit.png", rng)
    src = a.out / "delta_v_pca.npz"
    if src.exists():
        z = np.load(src)
        keep = [k for k, (i, j) in enumerate(z["pairs"]) if j == i + 1]
        dist_figure(z["P"][:, keep], [str(z["trans"][k]) for k in keep], z["status"], z["evr"],
                    f"{name}: Δv distribution, success vs failure — adjacent transitions (PCA fit on success Δv only)",
                    a.out / "delta_v_dist_succfit.png", rng)
    else:
        print(f"{src} 없음 — succfit 생략")


def pick_episodes(status, eps, st, n, seeds, rng, ok=None):
    """seeds 를 주면 그 에피소드만 (n 무시), 아니면 status==st (ok 가 있으면 ok 인 것) 중 n 개를 난수로."""
    idx = np.where((status == st) if ok is None else ((status == st) & ok))[0]
    if seeds:
        tail = {str(e).rsplit("/", 1)[-1]: i for i, e in enumerate(eps)}
        miss = [s for s in seeds if s not in tail or status[tail[s]] != st]
        if miss:
            raise SystemExit(f"seed 를 못 찾았거나 status 가 다르다: {miss}")
        return [tail[s] for s in seeds]
    return sorted(rng.choice(idx, size=min(n, len(idx)), replace=False))


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True, choices=list(DATASET_NAME))
    ap.add_argument("--cache", type=Path, nargs="+", help="pct_cache 캐시 폴더 latent/pct_vectors/<task>/<level> (--load 면 생략)")
    ap.add_argument("--tag", default=None, help="캐시 태그 폴더 (status 아래 태그가 하나면 생략)")
    ap.add_argument("--with-answer", action="store_true", help="answer 구간도 넣는다")
    ap.add_argument("--n-fail", type=int, default=10, help="그릴 실패 에피소드 수 (난수; --fail-eps 를 주면 무시)")
    ap.add_argument("--n-succ", type=int, default=10, help="그릴 성공 에피소드 수 (난수; --succ-eps 를 주면 무시)")
    ap.add_argument("--fail-eps", nargs="*", default=None, help="실패 에피소드 seed 지정 (--n-fail 무시)")
    ap.add_argument("--succ-eps", nargs="*", default=None, help="성공 에피소드 seed 지정 (--n-succ 무시)")
    ap.add_argument("--seed", type=int, default=0, help="에피소드 뽑기 난수")
    ap.add_argument("--out", type=Path, default=None, help="기본 metric/transition/figures/<dataset>")
    ap.add_argument("--load", action="store_true", help="<out>/delta_v_pca.npz 로 그림만 다시 (계산 없음)")
    ap.add_argument("--arrow-only", action="store_true", help="arrow 세 장만 그리고 overlay 는 생략")
    ap.add_argument("--dist", action="store_true", help="성공·실패 Δv 분포 겹친 그림 (succfit / balfit) 만 그린다. --cache 를 주면 balfit 을 새로 fit")
    a = ap.parse_args()
    a.out = a.out or TRANSITION_OUT / a.dataset
    if a.dist:
        a.out.mkdir(parents=True, exist_ok=True)
        draw_dist(a, DATASET_NAME[a.dataset])
        return
    fig_dir = a.out / "delta_v_overlay"
    fig_dir.mkdir(parents=True, exist_ok=True)

    name = DATASET_NAME[a.dataset]
    full = None
    if a.load:
        z = np.load(a.out / "delta_v_pca.npz")
        P, status, eps, evr, seg_names = z["P"], z["status"], z["eps"], z["evr"], list(z["seg_names"])
        pairs, trans = [tuple(p) for p in z["pairs"]], list(z["trans"])
        if "arrow_full" in z and z["arrow_full"].shape[1] == len(ARROW_FULL_COLS):
            full = z["arrow_full"]
        else:
            print("npz 의 arrow_full 이 없거나 옛 형식 — --cache 로 다시 계산해야 5120차원 열이 붙는다")
    else:
        if not a.cache:
            raise SystemExit("--cache 가 필요하다")
        P, pairs, trans, status, eps, evr, seg_names, full = compute(a)

    draw_arrows(P, pairs, trans, status, evr, name, a.out, full=full)
    if a.arrow_only:
        return
    short = [s.replace("Step ", "") for s in seg_names]
    sets = pair_sets(pairs, short)
    rng = np.random.default_rng(a.seed)
    for st, label, n, seeds in ((0, "failure", a.n_fail, a.fail_eps), (1, "success", a.n_succ, a.succ_eps)):
        for e in pick_episodes(status, eps, st, n, seeds, rng, ok=np.isfinite(P[:, :, 0]).any(1)):
            seed = str(eps[e]).rsplit("/", 1)[-1]
            overlay_episode(P, sets, trans, status, evr, e, EP_COLOR[label],
                            f"{name}: {label} seed {seed} over all success Δv (PCA fit on success)",
                            fig_dir / f"{label}_{seed}.png")
    print("saved to", fig_dir)


if __name__ == "__main__":
    main()
