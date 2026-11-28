#!/usr/bin/env python
"""KSC 2026 제출본. 로직 수정 금지.

4.2.2: 스텝 간 코사인 유사도 / 유클리드 거리 히트맵 (--metric cos | euclid). P(success) 곡선은 predict/plot.py --last-run 이 따로 그린다.

지표 (--metric)
    cos     (기본) 코사인 유사도. 칸 (i, j) = cos(E_i, E_j). 클수록 가깝다.
    euclid  유클리드 거리 ‖E_i − E_j‖. 작을수록 가깝다. 색은 뒤집은 viridis 라 두 지표 모두 "밝다 = 가깝다".
            출력 파일에 _euclid 가 붙는다 (cos 는 _cos). success_mean_cos.png, success_mean_euclid.png, cos_mean.csv, euclid_mean.csv.
            색 범위 기본값은 대각선(거리 0)을 빼고 잡는다.

입력
    --cache      inference/pct_cache.py 캐시 폴더 (latent/pct_vectors/<task>/<level>). 여러 개 가능 (GSM8K: test + train).
                 각 폴더의 success/ failure/ 아래 태그 폴더(p5-…-100 또는 p5-…-100_pad6) 에서 q = 100 (구간 마지막 토큰)
                 벡터만 꺼낸다. 빈 스텝(NaN, --pad-steps 캐시) 은 그 칸을 비운다.

그림 (metric/pointwise/figures/<dataset>/)
    success_mean_{cos,euclid}.png   성공 에피소드 평균 히트맵
    failure_mean_{cos,euclid}.png   실패 에피소드 평균 히트맵
    failure_episode_{cos,euclid}.png  실패 에피소드 하나의 히트맵 (--episode 로 지정. 기본: 모든 스텝을 가진 첫 실패 에피소드.
                       어떤 에피소드인지 제목과 CSV 에 남긴다)
    success_episode_{cos,euclid}.png  성공 에피소드 하나 (--success-episode 로 지정. 기본: 모든 스텝을 가진 첫 성공 에피소드)
    grid_{cos,euclid}.png  2×2 격자 [failure episode, failure mean; success episode, success mean]
    히트맵 칸 (i, j) = 구간 i 마지막 토큰과 구간 j 마지막 토큰의 코사인 유사도(또는 유클리드 거리). 평균은 두 구간을 다 가진 에피소드만.
    answer(터미널) 구간은 기본으로 뺀다 (4.2 의 step/status probing 그림과 맞춤; answer 마지막 토큰은 스텝들과
    코사인 0 근처라 정보도 없다). --keep-answer 로 남길 수 있다.
    세 그림은 같은 색 범위(--vmin/--vmax, 기본은 성공·실패 평균의 스텝끼리 칸 최소/최대; answer 칸은 범위 밖이면 눌린다) 를 쓴다.
    
CSV
    cos_mean.csv       group(success/failure/episode:<id>), seg_i, seg_j, cos, n   (episode 행은 성공·실패 각 하나)
    euclid_mean.csv    같은 열, 값 열 이름은 euclid   (--metric euclid)

Usage
    python metric/pointwise/distance.py --dataset plan \\
        --cache latent/pct_vectors/plan/CustomBabyAI-GoToRedBall-Small-4Dists-v0
    python metric/pointwise/distance.py --dataset gsm8k --cache latent/pct_vectors/gsm8k/gsm8k-test latent/pct_vectors/gsm8k/gsm8k-train
    python metric/pointwise/distance.py --metric euclid --dataset plan \\
        --cache latent/pct_vectors/plan/CustomBabyAI-GoToRedBall-Small-4Dists-v0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import ROOT, OUT, STATUSES, DATASET_NAME, Q_LAST, load_last_vectors   # noqa: E402

COS_RANGE = (0.75, 1.0)   # 코사인 히트맵 공통 색 범위 (네 데이터셋 스텝 칸 최소 0.80–0.93 을 다 덮는다)


# ---------------------------------------------------------------- 캐시 → 마지막 토큰 벡터: common.load_last_vectors


def cosine_matrices(X: np.ndarray) -> np.ndarray:
    """에피소드마다 구간×구간 코사인 유사도. 빈 구간(NaN) 이 낀 칸은 NaN."""
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    U = X / n                                                  # NaN 은 그대로 NaN
    return np.einsum("eid,ejd->eij", U, U)


def euclid_matrices(X: np.ndarray) -> np.ndarray:
    """에피소드마다 구간×구간 유클리드 거리 ‖x_i − x_j‖. 빈 구간(NaN) 이 낀 칸은 NaN.
    (n_ep, k, k, d) 차분을 만들지 않고 ‖a‖² + ‖b‖² − 2a·b 로 계산한다 (GSM8K 8천 에피소드면 차분은 6 GB)."""
    sq = np.einsum("eid,eid->ei", X, X)                       # (n_ep, k) ‖x_i‖²
    G = np.einsum("eid,ejd->eij", X, X)                        # (n_ep, k, k) x_i·x_j
    D2 = sq[:, :, None] + sq[:, None, :] - 2 * G
    return np.sqrt(np.clip(D2, 0, None))                       # 반올림으로 음수가 된 대각선 → 0


# 지표 이름 → (행렬 함수, 컬러바 라벨, cmap, 파일 접미사). 단색 보라 순차: 진하다 = 가깝다 (거리는 뒤집어서 같은 뜻).
METRICS = {
    "cos":    (cosine_matrices, "cosine similarity", "Purples",   "_cos"),
    "euclid": (euclid_matrices, "euclidean distance", "Purples_r", "_euclid"),
}


def mean_with_count(S: np.ndarray):
    """NaN 을 빼고 평균한 행렬과 칸마다 들어간 에피소드 수."""
    n = (~np.isnan(S)).sum(0)
    with np.errstate(invalid="ignore"):
        m = np.nanmean(S, axis=0) if len(S) else np.full(S.shape[1:], np.nan)
    return m, n


# ---------------------------------------------------------------- 그림

CMAP_LO = 0.25            # 단색 순차 cmap 의 흰색 쪽 끝을 이만큼 잘라낸다 (범위 밖으로 눌린 칸도 연보라로 보이게)


def _trim_cmap(name: str):
    """cmap 의 흰색 쪽 끝(CMAP_LO 이하) 을 버린 새 cmap. 뒤집은(_r) cmap 은 흰색이 위쪽이라 반대쪽을 자른다."""
    base = plt.get_cmap(name)
    lo, hi = (0.0, 1.0 - CMAP_LO) if name.endswith("_r") else (CMAP_LO, 1.0)
    return matplotlib.colors.LinearSegmentedColormap.from_list(f"{name}_trim", base(np.linspace(lo, hi, 256)))

def draw(M: np.ndarray, seg_names: list[str], title: str, path: Path, vmin: float, vmax: float,
         cbar_label: str = "cosine similarity", cmap: str = "viridis"):
    k = len(seg_names)
    cmap = _trim_cmap(cmap)
    c0, c1 = cmap(0.0), cmap(1.0)                              # cmap 양 끝 밝기로 "작은 값이 어두운가" 판단 → 글자색
    dark_low = sum(c0[:3]) < sum(c1[:3])
    fig, ax_h = plt.subplots(figsize=(0.9 * k + 2.2, 0.9 * k + 1.2))
    im = ax_h.imshow(M, vmin=vmin, vmax=vmax, cmap=cmap, origin="upper")
    fmt = ".2f" if vmax - vmin < 10 else ".0f"                 # 유클리드 거리는 수십~수백이라 소수 없이
    for i in range(k):
        for j in range(k):
            if not np.isnan(M[i, j]):
                low = M[i, j] < (vmin + vmax) / 2
                ax_h.text(j, i, f"{M[i, j]:{fmt}}", ha="center", va="center", fontsize=7,
                          color="white" if low == dark_low else "black")
    ax_h.set_xticks(range(k)); ax_h.set_xticklabels(seg_names, fontsize=8, rotation=30, ha="right")
    ax_h.set_yticks(range(k)); ax_h.set_yticklabels(seg_names, fontsize=8)
    ax_h.set_xlabel("segment (last token)", fontsize=9)
    fig.colorbar(im, ax=ax_h, fraction=0.046, pad=0.03, label=cbar_label)
    fig.suptitle(title, fontsize=10, y=0.995)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


GFS = 22                  # 격자 그림 글자 크기 (단일 컬럼 폭용) (눈금·칸 숫자는 GFS−2, 패널 제목 GFS+1)


def draw_grid(panels: list[tuple[str, np.ndarray]], seg_names: list[str], path: Path,
              vmin: float, vmax: float, cbar_label: str, cmap: str, suptitle: str | None = None):
    """논문용 2×2 격자: [failure episode, failure mean; success episode, success mean]. 컬러바는 오른쪽 열에 하나.
    panels = [(제목, M)] 네 개, 왼쪽 위부터 행 우선."""
    k = len(seg_names)
    cmap_t = _trim_cmap(cmap)
    dark_low = sum(cmap_t(0.0)[:3]) < sum(cmap_t(1.0)[:3])
    fmt = ".2f" if vmax - vmin < 10 else ".0f"
    cell = 0.9                                                # 히트맵 칸 한 변 (inch)
    hr = [cell * k, 0.45, cell * k]                           # 가운데 0.45 = 두 행 사이 간격 행
    fig = plt.figure(figsize=(2 * cell * k + 2.3, sum(hr) + 0.8))
    outer = fig.add_gridspec(1, 2, width_ratios=[2 * cell * k, 0.18], wspace=0.06,     # 패널 묶음 | 컬러바 (간격 좁게)
                             top=0.90 if suptitle else 0.98, bottom=0.05, left=0.07, right=0.9)
    gs = outer[0].subgridspec(len(hr), 2, height_ratios=hr, hspace=0.12, wspace=0.14)
    im = None
    for p_i, (title, M) in enumerate(panels):
        r, c = divmod(p_i, 2)
        ax_h = fig.add_subplot(gs[r * 2, c])
        im = ax_h.imshow(M, vmin=vmin, vmax=vmax, cmap=cmap_t, origin="upper")
        for i in range(k):
            for j in range(k):
                if not np.isnan(M[i, j]):
                    low = M[i, j] < (vmin + vmax) / 2
                    ax_h.text(j, i, f"{M[i, j]:{fmt}}", ha="center", va="center", fontsize=GFS - 3,
                              color="white" if low == dark_low else "black")
        short = [n.replace("Step ", "S") for n in seg_names]
        ax_h.set_xticks(range(k)); ax_h.set_xticklabels(short, fontsize=GFS - 2)
        ax_h.set_yticks(range(k)); ax_h.set_yticklabels(short, fontsize=GFS - 2)
        ax_h.set_xlim(-0.5, k - 0.5)
        if r == 1:
            ax_h.set_xlabel("step (last token)", fontsize=GFS)   # x 눈금 글자(S1…)는 두 행 다, 축 이름은 아래 행만
        ax_h.set_title(title, fontsize=GFS + 1, pad=6)
    cax = fig.add_subplot(outer[1])
    cb = fig.colorbar(im, cax=cax); cb.set_label(cbar_label, fontsize=GFS); cb.ax.tick_params(labelsize=GFS - 2)
    if vmax - vmin < 10:
        cb.set_ticks(np.round(np.arange(np.ceil(vmin * 20) / 20, vmax + 1e-9, 0.05), 2))   # 0.05 간격 눈금
    if suptitle:
        fig.suptitle(suptitle, fontsize=GFS + 2, y=0.99, x=0.49)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="metric/pointwise/figures/<dataset>/ 폴더 이름")
    ap.add_argument("--metric", choices=tuple(METRICS), default="cos",
                    help="cos = 코사인 유사도 (기본) | euclid = 유클리드 거리 (출력 파일에 _euclid 접미사)")
    ap.add_argument("--cache", type=Path, nargs="+", required=True, help="latent/pct_vectors/<task>/<level> (여러 개 가능)")
    ap.add_argument("--tag", default=None, help="캐시 태그 폴더 이름 (status 폴더 안에 하나뿐이면 생략)")
    ap.add_argument("--episode", default=None, help="failure_episode.png 에 쓸 에피소드 id (task/level/failure/seed)")
    ap.add_argument("--success-episode", default=None, help="success_episode.png 에 쓸 에피소드 id (task/level/success/seed)")
    ap.add_argument("--keep-answer", action="store_true", help="answer(터미널) 구간을 그림·CSV 에 남긴다 (기본: 뺌)")
    ap.add_argument("--n-steps", type=int, default=None,
                    help="스텝 수가 정확히 이 값인 에피소드만 쓴다 (pad 캐시처럼 스텝 수가 섞인 데이터용). "
                         "구간도 Step 1..N (+answer) 까지만 남긴다")
    ap.add_argument("--grid-out", type=Path, default=None, help="2×2 격자 그림 저장 경로 (기본 metric/pointwise/figures/<dataset>/grid{sfx}.png)")
    ap.add_argument("--vmin", type=float, default=None)
    ap.add_argument("--vmax", type=float, default=None)
    a = ap.parse_args()
    out = OUT / a.dataset

    X, episodes, status, seg_names, n_steps = load_last_vectors(a.cache, a.tag)
    if a.n_steps is not None:                                  # 스텝 수 고정: 에피소드 필터 + 구간 자르기
        keep = n_steps == a.n_steps
        X, status = X[keep], status[keep]
        episodes = [e for e, k in zip(episodes, keep) if k]
        has_ans = seg_names[-1] == "answer"
        X = np.concatenate([X[:, :a.n_steps], X[:, -1:]], 1) if has_ans else X[:, :a.n_steps]
        seg_names = seg_names[:a.n_steps] + (seg_names[-1:] if has_ans else [])
        print(f"--n-steps {a.n_steps}: {len(episodes)} episodes (success {int(status.sum())} / "
              f"failure {int((status == 0).sum())}), segments {seg_names}")
    if not a.keep_answer and seg_names[-1] == "answer":
        X, seg_names = X[:, :-1], seg_names[:-1]
        print(f"answer 구간 제외 → segments {seg_names}")
    matrices, cbar_label, cmap, sfx = METRICS[a.metric]
    S = matrices(X)                                            # (n_ep, k, k)
    k = len(seg_names)
    ep_idx = {e: i for i, e in enumerate(episodes)}

    means, rows_cos = {}, []
    for name, code in (("success", 1), ("failure", 0)):
        M, n = mean_with_count(S[status == code])
        means[name] = (M, n)
        rows_cos += [dict(group=name, seg_i=seg_names[i], seg_j=seg_names[j], **{a.metric: M[i, j]}, n=int(n[i, j]))
                     for i in range(k) for j in range(k)]
    # 색 범위: 기본은 스텝끼리 칸만 (answer 마지막 토큰은 스텝들과 코사인이 0 근처라 범위에 넣으면 스텝 간 차이가 안 보인다.
    # answer 칸은 범위 밖이면 가장 어두운 색으로 눌리고 숫자는 그대로 찍힌다)
    # 유클리드는 대각선이 항상 0 이라 범위에서 빼야 스텝 간 차이가 보인다.
    step_cells = [m[:k - 1, :k - 1] if seg_names[-1] == "answer" else m for m, _ in means.values()]
    if a.metric == "euclid":
        step_cells = [np.where(np.eye(len(m), dtype=bool), np.nan, m) for m in step_cells]
    # 코사인은 데이터셋끼리 같은 색 범위 (COS_RANGE) — 그림 간 비교용. 유클리드는 데이터 범위. --vmin/--vmax 가 우선.
    dflt = COS_RANGE if a.metric == "cos" else (float(np.nanmin(step_cells)), float(np.nanmax(step_cells)))
    vmin = a.vmin if a.vmin is not None else dflt[0]
    vmax = a.vmax if a.vmax is not None else dflt[1]

    panels = {}                                                # 격자 그림용: (이름, M)
    for name, code in (("success", 1), ("failure", 0)):
        M, n = means[name]
        panels[f"{name} mean"] = (f"{name} mean (n={int(n.max())})", M)
        draw(M, seg_names, f"{a.dataset}: {name} episodes (n={int(n.max())}) — mean {cbar_label}",
             out / f"{name}_mean{sfx}.png", vmin, vmax, cbar_label, cmap)

    for name, code, chosen in (("failure", 0, a.episode), ("success", 1, a.success_episode)):
        if chosen:
            ep = chosen
        else:                                                  # 기본: 모든 스텝 칸이 있는 첫 에피소드
            full = np.flatnonzero((status == code) & ~np.isnan(S).any(axis=(1, 2)))
            if len(full) == 0:
                raise SystemExit(f"모든 구간을 가진 {name} 에피소드가 없다 — --episode/--success-episode 로 지정")
            ep = episodes[int(full[0])]
        if ep not in ep_idx:
            raise SystemExit(f"캐시에 없는 에피소드: {ep}")
        M1 = S[ep_idx[ep]]
        print(f"{name} episode: {ep}")
        panels[f"{name} episode"] = (f"{name} episode ({'/'.join(ep.split('/')[-2:])})", M1)
        rows_cos += [dict(group=f"episode:{ep}", seg_i=seg_names[i], seg_j=seg_names[j], **{a.metric: M1[i, j]},
                          n=int(not np.isnan(M1[i, j]))) for i in range(k) for j in range(k)]
        draw(M1, seg_names, f"{a.dataset}: {name} episode {ep.split('/')[-1]} — {cbar_label}",
             out / f"{name}_episode{sfx}.png", vmin, vmax, cbar_label, cmap)

    order = [panels[k] for k in ("failure episode", "failure mean", "success episode", "success mean")]
    draw_grid(order, seg_names, a.grid_out or out / f"grid{sfx}.png", vmin, vmax, cbar_label, cmap, suptitle=DATASET_NAME.get(a.dataset.split("_")[0], a.dataset))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_cos).to_csv(out / f"{a.metric}_mean.csv", index=False)
    print(f"saved → {out}/  (success_mean{sfx}.png, failure_mean{sfx}.png, failure_episode{sfx}.png, "
          f"success_episode{sfx}.png, grid{sfx}.png, {a.metric}_mean.csv)")
    for name in ("success", "failure"):
        M, _ = means[name]
        print(f"\n{name} mean {cbar_label} (adjacent): " + "  ".join(
            f"{seg_names[i]}→{seg_names[i + 1]} {M[i, i + 1]:.3f}" for i in range(k - 1)))


if __name__ == "__main__":
    main()
