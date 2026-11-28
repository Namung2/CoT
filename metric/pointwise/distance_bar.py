#!/usr/bin/env python
"""KSC 2026 제출본. 로직 수정 금지.
4.2: 인접 step 전이(S1→S2, S2→S3, …)의 거리를 success / failure 로 나눠 평균 ± 95% CI 막대로 그린다 (그림 4 대체).

보려는 것: 전이마다 failure 의 인접 step 마지막 토큰 거리가 success 와 다른가. 히트맵(distance.py) 은 모든 쌍을
한 색으로 눌러 성공·실패 차이가 안 보이므로, 인접 전이만 막대로 놓고 그 위에 검정 결과(*) 를 함께 표시한다.

입력 (--data NAME SOURCE PRED 를 데이터셋마다 반복)
    NAME    plan | decompose | gsmplus (패널 제목·CSV 의 dataset 열)
    SOURCE  latent/pct_vectors/<task>/<level> 캐시 폴더. (옛 pct_distance.py 의 pairs.npz 경로도 받지만 그 스크립트와 산출물은
            2026-11-09 삭제 — 캐시에서 직접 계산해도 같은 값, |Δ| < 1e-5)
            (gsmplus 처럼 pairs.npz 가 없는 경우; distance.load_last_vectors 로 q=100 벡터를 읽어 직접 계산).
            캐시 폴더가 여러 개면 쉼표로 잇는다 (gsm8k: latent/pct_vectors/gsm8k/gsm8k-test,latent/pct_vectors/gsm8k/gsm8k-train)
    PRED    predict/probing.py --label status 의 test_pred.parquet. distance_test.py 와 같은 모집단(test 에 든 에피소드)
            으로 맞추기 위해 여기 있는 에피소드만 쓴다. "-" 를 주면 SOURCE 의 모든 에피소드.

정의 (step 구간만, answer 제외)
    d_t   = 전이 (step t−1 → step t) 의 거리. cos: 1 − cos(h_{t−1}, h_t), euclid: ‖h_{t−1} − h_t‖ (h = step 마지막 토큰).
    막대  = success / failure 에피소드의 d_t 평균, 오차막대 = 95% CI (1.96·sd/√n), 그 전이를 가진 에피소드만.
    검정  = 전이별 success vs failure Mann–Whitney U (양측), 효과 크기 rank-biserial r (> 0: failure 가 멀다).
            유의 = p < 0.05 이고 |r| ≥ 0.1 (distance_test.py 와 같은 기준) → 막대 위 *.

출력 (--out-dir, 기본 metric/pointwise/figures/)
    <dataset>/distance_bar.png   그 데이터셋만: 2 행 (cos / euclid) × 1
    <dataset>/distance_bar.csv   dataset, metric, transition, mean_s, ci_s, sd_s, n_s, mean_f, ci_f, sd_f, n_f, delta(=F−S),
                                   rank_biserial, cohen_d, p_two_sided, sig
    distance_bar_all.png         2 행 (cos / euclid) × 데이터셋 열 (--layout metric-rows, 기본). 논문 그림.
                                   --layout dataset-rows 면 데이터셋 행 × 지표 열 (단일 칼럼 폭용, 글자 큼)

Usage
    python metric/pointwise/distance_bar.py \\
        --data plan latent/pct_vectors/plan/CustomBabyAI-GoToRedBall-Small-4Dists-v0 \\
                    predict/output/plan_status_notitle_last_token/test_pred.parquet \\
        --data decompose latent/pct_vectors/decompose/BabyAI-GoTo-v0 \\
                    predict/output/decompose_status_notitle_last_token/test_pred.parquet \\
        --data gsmplus latent/pct_vectors/gsmplus/gsmplus-test predict/output/gsmplus_status_last_token/test_pred.parquet \\
        --data gsm8k latent/pct_vectors/gsm8k/gsm8k-test,latent/pct_vectors/gsm8k/gsm8k-train predict/output/gsm8k_status_last_token/test_pred.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import ROOT, OUT, COLOR, DATASET_NAME, SIG_P, SIG_R, load_pred, mwu   # noqa: E402
from common import load_cache_adjacent as load_cache                                 # noqa: E402

GROUPS = {"success": ("success", COLOR["success"]), "failure": ("failure", COLOR["failure"])}   # 색은 predict/plot.py 와 동일
METRICS = {"cos": "cosine distance", "euclid": "euclidean distance"}
FS = 14                                                          # 기본 글씨 크기 (success rate 그림과 동일)


# ---------------------------------------------------------------- 로딩: 에피소드 × 전이 거리

def _adjacent(M: np.ndarray) -> np.ndarray:
    """(n_ep, S, S) 행렬 → (n_ep, S−1) 인접 전이 값 M[t−1, t]."""
    S = M.shape[1]
    return np.stack([M[:, t - 1, t] for t in range(1, S)], 1)


def load_pairs(path: Path):
    """pairs.npz → cos/euc 인접 전이 (n_ep, S−1), key ["level/status/seed"], steps. 없는 step 전이는 NaN."""
    z = np.load(path, allow_pickle=True)
    level = Path(path).resolve().parents[1].name
    seg_names = [str(s) for s in z["seg_names"]]
    steps = [s for s in seg_names if s != "answer"]
    rows = [int(np.where((z["row_seg"] == s) & (z["row_pct"] == 100))[0][0]) for s in steps]
    valid = z["seg_len"][:, [seg_names.index(s) for s in steps]] > 0           # (n_ep, S)
    out = {}
    for name, keyz in (("cos", "cos"), ("euclid", "euc")):
        D = _adjacent(z[keyz][:, rows][:, :, rows].astype(np.float64))
        D[~(valid[:, :-1] & valid[:, 1:])] = np.nan
        out[name] = D
    key = [f"{level}/{st}/{int(seed)}" for st, seed in zip(z["status"], z["seeds"])]
    return out, key, steps


# load_cache: common.load_cache_adjacent


def load_dataset(name: str, source: str, pred: str, tag: str | None):
    srcs = [Path(s) for s in source.split(",")]
    D, key, steps = load_pairs(srcs[0]) if len(srcs) == 1 and srcs[0].is_file() else load_cache(srcs, tag)
    status = np.array([1 if k.split("/")[-2] == "success" else 0 for k in key], np.int8)
    keep = np.ones(len(key), bool)
    if pred != "-":
        P = load_pred(Path(pred), steps)
        keep = np.array([k in P for k in key])
    print(f"[{name}] {len(key)} episodes, steps {steps}, in test {int(keep.sum())} "
          f"(success {int(status[keep].sum())} / failure {int((status[keep] == 0).sum())})")
    return {m: d[keep] for m, d in D.items()}, status[keep], steps


# ---------------------------------------------------------------- 통계

def stats_table(name: str, D: dict[str, np.ndarray], status: np.ndarray, steps: list[str]) -> pd.DataFrame:
    rows = []
    for metric, d in D.items():
        for t in range(d.shape[1]):
            f, s = d[status == 0, t], d[status == 1, t]
            f, s = f[~np.isnan(f)], s[~np.isnan(s)]
            r = mwu(f, s) or {}
            row = dict(dataset=name, metric=metric, transition=f"{steps[t]}→{steps[t + 1]}",
                       t=t + 1, short=f"S{t + 1}→S{t + 2}")
            for g, x in (("s", s), ("f", f)):
                sd = x.std(ddof=1) if len(x) > 1 else np.nan
                row.update({f"mean_{g}": float(x.mean()) if len(x) else np.nan, f"sd_{g}": float(sd),
                            f"ci_{g}": float(1.96 * sd / np.sqrt(len(x))) if len(x) > 1 else np.nan, f"n_{g}": int(len(x))})
            row.update(delta=row["mean_f"] - row["mean_s"], median_s=float(np.median(s)), median_f=float(np.median(f)),
                       rank_biserial=r.get("rank_biserial", np.nan), cohen_d=r.get("cohen_d", np.nan),
                       p_two_sided=r.get("p_two_sided", np.nan))
            row["sig"] = bool(row["p_two_sided"] < SIG_P and abs(row["rank_biserial"]) >= SIG_R)
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 그림

def _bar_axes(ax, tab: pd.DataFrame, title: str | None, ylabel: str | None, legend: bool,
              fs: int = FS, n_in_legend: bool = True, tick_short: bool = False, xlabel: str | None = None):
    """막대 한 패널. n_in_legend: 범례 라벨에 n 포함. tick_short: 눈금을 'S1→S2' 대신 '1→2' 로 (좁은 패널용)."""
    tab = tab.sort_values("t")
    x = np.arange(len(tab))
    w = 0.38
    top = 0.0
    ns = {}
    for k, (g, (label, color)) in enumerate(GROUPS.items()):
        s = "s" if g == "success" else "f"
        ns[g] = int(tab[f"n_{s}"].max())
        ax.bar(x + (k - 0.5) * w, tab[f"mean_{s}"], w, yerr=tab[f"ci_{s}"], color=color, alpha=0.85,
               error_kw=dict(ecolor="black", elinewidth=1.1, capsize=3),
               label=f"{label} (n={ns[g]:,})" if n_in_legend else label)
        top = max(top, float((tab[f"mean_{s}"] + tab[f"ci_{s}"]).max()))
    for xi, (_, r) in zip(x, tab.iterrows()):                   # 유의한 전이에 *
        if r["sig"]:
            y = max(r["mean_s"] + r["ci_s"], r["mean_f"] + r["ci_f"])
            ax.text(xi, y + 0.02 * top, "*", ha="center", va="bottom", fontsize=fs + 4, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(tab["short"].str.replace("S", "") if tick_short else tab["short"],
                       fontsize=fs - 3 if tick_short else fs - 1)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4))
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=fs - 2)
    ax.tick_params(axis="y", labelsize=fs - 2)
    ax.set_ylim(0, top * 1.3)                                  # 범례·* 자리
    ax.spines[["top", "right"]].set_visible(False)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=fs - 1)
    if title:
        ax.set_title(title, fontsize=fs + 1)
    if legend:
        ax.legend(frameon=False, fontsize=fs - 3, loc="upper left", handlelength=1.2, borderaxespad=0.2)


def draw(tabs: dict[str, pd.DataFrame], metrics: list[str], path: Path, layout: str = "metric-rows"):
    """metric-rows: 행 = metric, 열 = 데이터셋 (가로로 긴 그림, 2 단 폭용). 전이 수가 다르면 패널 폭을 그에 맞춘다.
    dataset-rows: 행 = 데이터셋, 열 = metric (세로로 긴 그림, 단일 칼럼 폭용). 열 제목 = 지표, 행의 y 라벨 = 데이터셋 + n,
                  범례는 첫 패널에만, 눈금은 '1→2' 형식."""
    names = list(tabs)
    if layout == "metric-rows":
        widths = [max(tabs[n]["t"].max(), 3) for n in names]
        fig, axes = plt.subplots(len(metrics), len(names), figsize=(1.05 * sum(widths) + 1.0, 2.9 * len(metrics)),
                                 gridspec_kw=dict(width_ratios=widths), squeeze=False)
        for i, m in enumerate(metrics):
            for j, n in enumerate(names):
                _bar_axes(axes[i, j], tabs[n][tabs[n]["metric"] == m],
                          DATASET_NAME.get(n, n) if i == 0 else None, METRICS[m] if j == 0 else None,
                          legend=(i == 0))                   # n 이 데이터셋마다 다르므로 윗행 패널마다 범례
    else:
        fs = FS + 3                                          # 칼럼 폭(약 절반)으로 줄어도 8pt 정도 남도록
        fig, axes = plt.subplots(len(names), len(metrics), figsize=(3.9 * len(metrics), 2.3 * len(names)),
                                 squeeze=False)
        for i, n in enumerate(names):
            t = tabs[n]
            ylab = f"{DATASET_NAME.get(n, n)}\n(n={int(t['n_s'].max()):,} / {int(t['n_f'].max()):,})"
            for j, m in enumerate(metrics):
                _bar_axes(axes[i, j], t[t["metric"] == m],
                          METRICS[m] if i == 0 else None, ylab if j == 0 else None,
                          legend=(i == 0 and j == 0), fs=fs, n_in_legend=False, tick_short=True,
                          xlabel="step transition" if i == len(names) - 1 else None)
                if j == 0:
                    axes[i, j].yaxis.label.set_fontsize(fs - 3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"saved → {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs=3, action="append", metavar=("NAME", "SOURCE", "PRED"), required=True,
                    help="데이터셋 하나: 이름, pairs.npz 또는 pct_vectors 캐시 폴더, test_pred.parquet (또는 -)")
    ap.add_argument("--tag", default=None, help="캐시 태그 폴더 (status 폴더 안에 하나뿐이면 생략)")
    ap.add_argument("--out-dir", type=Path, default=OUT, help="루트. 데이터셋별 결과는 <out-dir>/<dataset>/")
    ap.add_argument("--layout", choices=("metric-rows", "dataset-rows"), default="metric-rows",
                    help="metric-rows = 지표 행 × 데이터셋 열 (기본, 가로형) | dataset-rows = 데이터셋 행 × 지표 열 (세로형, 단일 칼럼용)")
    a = ap.parse_args()

    tabs = {}
    for name, source, pred in a.data:
        D, status, steps = load_dataset(name, source, pred, a.tag)
        tabs[name] = stats_table(name, D, status, steps)
    for name, tab in tabs.items():                                   # 데이터셋별 png + csv
        (a.out_dir / name).mkdir(parents=True, exist_ok=True)
        draw({name: tab}, list(METRICS), a.out_dir / name / "distance_bar.png", a.layout)
        tab.to_csv(a.out_dir / name / "distance_bar.csv", index=False)
    draw(tabs, list(METRICS), a.out_dir / "distance_bar_all.png", a.layout)   # 합본 한 장
    df = pd.concat(tabs.values(), ignore_index=True)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(df[["dataset", "metric", "short", "n_s", "n_f", "mean_s", "mean_f", "delta", "rank_biserial",
                  "p_two_sided", "sig"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
