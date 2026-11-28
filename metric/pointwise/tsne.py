#!/usr/bin/env python
"""
스텝 마지막 토큰 은닉 상태의 t-SNE (전 스텝 한 장).

입력
    --cache     inference/pct_cache.py 캐시 폴더 (latent/pct_vectors/<task>/<level>). common.load_last_vectors 로
                q = 100 (구간 마지막 토큰) 벡터만 꺼낸다. answer 구간은 뺀다 (--keep-answer 로 남김).
    --per-status  success / failure 각각 최대 이만큼 에피소드를 무작위 추출 (기본 2000). 적은 쪽은 있는 만큼.

그림 (metric/pointwise/figures/<dataset>/)
    tsne_steps.png   점 하나 = (에피소드, 스텝) 의 마지막 토큰. 색 = 스텝 번호 (viridis), 마커 = success ○ / failure ×.
                     (--centroids 를 주면 (status, step) 중심점 마커를 success 빨강 / failure navy 로 덧그린다)
    tsne_status.png  같은 좌표, 색 = status (success 빨강 / failure navy). 스텝 중심에 S1.. 위치 라벨 (--no-centroids 로 끔).
    좌표는 데이터셋 폴더에 저장한다 (metric/pointwise/figures/<dataset>/).
        tsne_steps.csv   점 좌표  episode, status, step, x, y                     (tsne_steps 그림의 데이터)
        tsne_status.csv  (status, step) 중심점  status, step, n_episodes, x, y, dist_success_failure
                         (tsne_status 그림의 S1.. 라벨 위치; dist = 같은 step 의 success/failure 중심 거리, 두 status 다 있을 때)
    --from-csv 를 주면 tsne_steps.csv 의 저장된 좌표로 그림만 다시 그린다 (tsne_status.csv 도 다시 쓴다).
    --combine plan decompose gsmplus 로 데이터셋별 tsne_steps.csv 를 가로로 이어 붙인 tsne_steps_all.png, tsne_status_all.png
    를 metric/pointwise/figures/ 바로 아래에 만든다 (루트에는 이 두 png 만).

Usage
    python metric/pointwise/tsne.py --dataset gsmplus   --cache latent/pct_vectors/gsmplus/gsmplus-test
    python metric/pointwise/tsne.py --dataset decompose --cache latent/pct_vectors/decompose/BabyAI-GoTo-v0
    python metric/pointwise/tsne.py --dataset plan      --cache latent/pct_vectors/plan/CustomBabyAI-GoToRedBall-Small-4Dists-v0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import ROOT, OUT, COLOR, DATASET_NAME, load_last_vectors   # noqa: E402

MARKER = {"success": "o", "failure": "x"}
FS = 30


def load_rows(dataset: str) -> pd.DataFrame:
    """metric/pointwise/figures/<dataset>/tsne_steps.csv."""
    f = OUT / dataset / "tsne_steps.csv"
    if not f.exists():
        raise SystemExit(f"no {f} — --cache 로 먼저 돌려라")
    return pd.read_csv(f)


def status_summary(rows: pd.DataFrame) -> pd.DataFrame:
    """(status, step) 중심점과 에피소드 수, 같은 step 의 success/failure 중심 거리."""
    g = rows.groupby(["status", "step"])
    c = g[["x", "y"]].mean(); c["n_episodes"] = g.episode.nunique()
    c = c.reset_index()
    piv = c.pivot(index="step", columns="status", values=["x", "y"])
    if {"success", "failure"} <= set(c.status.unique()):
        dist = np.hypot(piv["x"]["success"] - piv["x"]["failure"], piv["y"]["success"] - piv["y"]["failure"])
        c["dist_success_failure"] = c.step.map(dist)
    else:
        c["dist_success_failure"] = np.nan
    return c[["status", "step", "n_episodes", "x", "y", "dist_success_failure"]]


def save_rows(dataset: str, rows: pd.DataFrame):
    """metric/pointwise/figures/<dataset>/ 에 tsne_steps.csv (점) 과 tsne_status.csv (중심점 요약) 를 쓴다."""
    d = OUT / dataset
    d.mkdir(parents=True, exist_ok=True)
    rows[["episode", "status", "step", "x", "y"]].to_csv(d / "tsne_steps.csv", index=False)
    status_summary(rows).to_csv(d / "tsne_status.csv", index=False)


def sample_balanced(status: np.ndarray, per_status: int, rng: np.random.Generator) -> np.ndarray:
    keep = []
    for code in (1, 0):
        idx = np.flatnonzero(status == code)
        if len(idx) > per_status:
            idx = rng.choice(idx, per_status, replace=False)
        keep.append(idx)
    return np.sort(np.concatenate(keep))


def draw_steps(rows: pd.DataFrame, n_seg: int, title: str, out: Path, centroids: bool):
    cmap = plt.get_cmap("viridis", n_seg)
    fig, ax = plt.subplots(figsize=(7.2, 6.6))
    for st in ("success", "failure"):
        m = rows["status"] == st
        ax.scatter(rows.x[m], rows.y[m], c=rows.step[m] - 1, cmap=cmap, vmin=-0.5, vmax=n_seg - 0.5,
                   marker=MARKER[st], s=9 if st == "success" else 12, alpha=0.45, linewidths=0.8,
                   edgecolors="none" if st == "success" else None, rasterized=True)
    if centroids:
        for st in ("success", "failure"):
            c = rows[rows["status"] == st].groupby("step")[["x", "y"]].mean()
            ax.scatter(c.x, c.y, s=130, color=COLOR[st], marker=MARKER[st], linewidths=2.5,
                       edgecolors="white" if st == "success" else None, zorder=6)
            for t, r in c.iterrows():
                ax.annotate(f"S{t}", (r.x, r.y), textcoords="offset points", xytext=(7, 5),
                            fontsize=FS - 3, color=COLOR[st], weight="bold", zorder=7)
    _finish(ax, title)
    step_handles = [Line2D([], [], ls="", marker="s", ms=10, color=cmap(i), label=f"S{i + 1}") for i in range(n_seg)]
    status_handles = [Line2D([], [], ls="", marker=MARKER[st], ms=8, color="dimgray", label=st) for st in ("success", "failure")]
    if centroids:
        status_handles += [Line2D([], [], ls="", marker=MARKER[st], ms=9, color=COLOR[st], label=f"{st} centroid")
                           for st in ("success", "failure")]
    leg1 = ax.legend(handles=step_handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False,
                     fontsize=FS - 2, title="step", title_fontsize=FS - 2)
    ax.add_artist(leg1)
    ax.legend(handles=status_handles, loc="upper left", bbox_to_anchor=(1.01, 0.55), frameon=False, fontsize=FS - 2)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_status(rows: pd.DataFrame, n_seg: int, title: str, out: Path, centroids: bool):
    fig, ax = plt.subplots(figsize=(7.2, 6.6))
    # 한쪽이 다른 쪽을 덮지 않도록 점 순서를 섞어서 그린다 (마커가 달라 두 번 그리되, 섞은 순서를 블록으로 번갈아)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(rows))
    for blk in np.array_split(order, 20):
        sub = rows.iloc[blk]
        for st in ("success", "failure"):
            m = sub["status"] == st
            ax.scatter(sub.x[m], sub.y[m], color=COLOR[st], marker=MARKER[st], s=9 if st == "success" else 12,
                       alpha=0.4, linewidths=0.8, edgecolors="none" if st == "success" else None, rasterized=True)
    handles = [Line2D([], [], ls="", marker=MARKER[st], ms=8, color=COLOR[st],
                      label=f"{st} ({rows[rows.status == st].episode.nunique()} episodes)") for st in ("success", "failure")]
    if centroids:                                           # 스텝 위치 안내용: 두 status 합친 중심점에 S 라벨
        c = rows.groupby("step")[["x", "y"]].mean()
        for t, r in c.iterrows():
            ax.annotate(f"S{t}", (r.x, r.y), ha="center", va="center", fontsize=FS - 1, weight="bold", color="black",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8), zorder=7)
    _finish(ax, title)
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=FS - 2)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _finish(ax, title: str):
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_axis_off()                                        # t-SNE 축은 의미가 없어 테두리까지 다 뺀다
    ax.set_title(title, fontsize=FS)


def _scatter_steps(ax, rows, n_seg, cmap):
    for st in ("success", "failure"):
        m = rows["status"] == st
        ax.scatter(rows.x[m], rows.y[m], c=rows.step[m] - 1, cmap=cmap, vmin=-0.5, vmax=n_seg - 0.5,
                   marker=MARKER[st], s=7 if st == "success" else 10, alpha=0.45, linewidths=0.7,
                   edgecolors="none" if st == "success" else None, rasterized=True)


def _scatter_status(ax, rows, labels: bool):
    rng = np.random.default_rng(0)
    for blk in np.array_split(rng.permutation(len(rows)), 20):
        sub = rows.iloc[blk]
        for st in ("success", "failure"):
            m = sub["status"] == st
            ax.scatter(sub.x[m], sub.y[m], color=COLOR[st], marker=MARKER[st], s=7 if st == "success" else 10,
                       alpha=0.4, linewidths=0.7, edgecolors="none" if st == "success" else None, rasterized=True)
    if labels:
        for t, r in rows.groupby("step")[["x", "y"]].mean().iterrows():
            ax.annotate(f"S{t}", (r.x, r.y), ha="center", va="center", fontsize=FS - 2, weight="bold", color="black",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8), zorder=7)


def combine(datasets: list[str], out_dir: Path, labels: bool):
    """여러 데이터셋의 저장된 좌표를 가로로 이어 붙인 논문용 그림 두 장: tsne_steps_all.png, tsne_status_all.png."""
    rows_all = {ds: load_rows(ds) for ds in datasets}
    n_seg = max(int(r.step.max()) for r in rows_all.values())
    cmap = plt.get_cmap("viridis", n_seg)
    k = len(datasets)

    # (a) 스텝 색
    fig, axes = plt.subplots(1, k, figsize=(5.2 * k + 2.4, 5.6))
    for ax, ds in zip(np.atleast_1d(axes), datasets):
        rows = rows_all[ds]
        _scatter_steps(ax, rows, n_seg, cmap)
        ax.set_axis_off()
        ax.set_title(DATASET_NAME.get(ds, ds), fontsize=FS + 2, pad=10)
    step_handles = [Line2D([], [], ls="", marker="s", ms=16, color=cmap(i), label=f"S{i + 1}") for i in range(n_seg)]
    status_handles = [Line2D([], [], ls="", marker=MARKER[st], ms=13, mew=2.5, color="dimgray", label=st) for st in ("success", "failure")]
    fig.legend(handles=step_handles + status_handles, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False,
               fontsize=FS, title="step / status", title_fontsize=FS, labelspacing=0.6)
    fig.tight_layout()
    fig.savefig(out_dir / "tsne_steps_all.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # (b) status 색
    fig, axes = plt.subplots(1, k, figsize=(5.2 * k + 2.4, 6.3))
    for ax, ds in zip(np.atleast_1d(axes), datasets):
        rows = rows_all[ds]
        _scatter_status(ax, rows, labels)
        ax.set_axis_off()
        n_s, n_f = rows[rows.status == "success"].episode.nunique(), rows[rows.status == "failure"].episode.nunique()
        ax.set_title(DATASET_NAME.get(ds, ds), fontsize=FS, pad=36)
        ax.text(0.5, 1.03, f"success {n_s} / failure {n_f} episodes", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=FS - 10, color="dimgray")
    handles = [Line2D([], [], ls="", marker=MARKER[st], ms=13, mew=2.5, color=COLOR[st], label=st) for st in ("success", "failure")]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=FS)
    fig.tight_layout()
    fig.savefig(out_dir / "tsne_status_all.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved → {out_dir}/tsne_steps_all.png, tsne_status_all.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=None, help="metric/pointwise/figures/<dataset>/ 폴더 이름")
    ap.add_argument("--combine", nargs="+", default=None, metavar="DATASET",
                    help="tsne_steps.csv 의 저장된 좌표를 가로로 이어 붙인 논문용 그림 (metric/pointwise/figures/tsne_{steps,status}_all.png)")
    ap.add_argument("--cache", type=Path, nargs="+", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--per-status", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pca", type=int, default=50, help="t-SNE 전 PCA 차원 (0 이면 생략)")
    ap.add_argument("--perplexity", type=float, default=30.0)
    ap.add_argument("--keep-answer", action="store_true")
    ap.add_argument("--centroids", action="store_true",
                    help="tsne_steps 에 (status, step) 중심점 마커를 그린다; --combine 의 status 그림에 S 라벨을 넣는다 (기본: 안 그림)")
    ap.add_argument("--no-centroids", action="store_true", help="tsne_status 의 S1.. 스텝 위치 라벨을 뺀다")
    ap.add_argument("--from-csv", action="store_true", help="tsne_steps.csv 의 저장된 좌표로 그림만 다시 그린다")
    ap.add_argument("--out", type=Path, default=None, help="기본 metric/pointwise/figures/<dataset>/tsne_steps.png")
    a = ap.parse_args()
    if a.combine:
        combine(a.combine, a.out or OUT, a.centroids)       # 합본 status 그림의 S 라벨은 --centroids 줄 때만
        return
    if not a.dataset:
        raise SystemExit("--dataset 또는 --combine")
    out = a.out or OUT / a.dataset / "tsne_steps.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    if a.from_csv:
        rows = load_rows(a.dataset)
        n_seg = int(rows.step.max())
        save_rows(a.dataset, rows)                       # tsne_status.csv 요약도 같이 갱신
    else:
        if not a.cache:
            raise SystemExit("--cache 가 필요하다 (--from-csv 가 아니면)")
        rng = np.random.default_rng(a.seed)
        X, episodes, status, seg_names, _ = load_last_vectors(a.cache, a.tag)
        if not a.keep_answer and seg_names[-1] == "answer":
            X, seg_names = X[:, :-1], seg_names[:-1]
        keep = sample_balanced(status, a.per_status, rng)
        X, status = X[keep], status[keep]
        episodes = [episodes[i] for i in keep]
        print(f"sampled {len(keep)} episodes (success {int(status.sum())} / failure {int((status == 0).sum())}), steps {seg_names}")

        # (에피소드, 스텝) 행으로 펼치고 빈 스텝(NaN) 은 뺀다
        n_ep, n_seg, d = X.shape
        rows = pd.DataFrame({"episode": np.repeat(episodes, n_seg),
                             "status": np.repeat(np.where(status == 1, "success", "failure"), n_seg),
                             "step": np.tile(np.arange(1, n_seg + 1), n_ep)})
        F = X.reshape(-1, d)
        valid = ~np.isnan(F).any(1)
        F, rows = F[valid].astype(np.float32), rows[valid].reset_index(drop=True)
        print(f"{len(F)} points")

        Z = PCA(a.pca, random_state=a.seed).fit_transform(F) if a.pca and a.pca < d else F
        Y = TSNE(2, perplexity=a.perplexity, init="pca", random_state=a.seed).fit_transform(Z)
        rows["x"], rows["y"] = Y[:, 0], Y[:, 1]
        save_rows(a.dataset, rows)

    n_s = rows[rows.status == "success"].episode.nunique()
    n_f = rows[rows.status == "failure"].episode.nunique()
    name = DATASET_NAME.get(a.dataset, a.dataset)
    draw_steps(rows, n_seg, f"{name}: step last-token states, t-SNE (success {n_s} / failure {n_f} episodes)",
               out, a.centroids)
    draw_status(rows, n_seg, f"{name}: step last-token states, t-SNE, colored by status",
                out.with_name(out.stem.replace("steps", "status") + out.suffix), not a.no_centroids)

    # 2D 중심점 간 거리 (tsne_status.csv 와 같은 값)
    summ = status_summary(rows)
    print("\nstep  |centroid_success − centroid_failure| (t-SNE 2D)")
    for t, dd in summ.drop_duplicates("step").set_index("step").dist_success_failure.items():
        if not np.isnan(dd):
            print(f"S{t}: {dd:.2f}")
    print(f"\nsaved → {out}, {out.with_name(out.stem.replace('steps', 'status') + out.suffix)}  (+ {OUT / a.dataset}/tsne_steps.csv, tsne_status.csv)")


if __name__ == "__main__":
    main()
