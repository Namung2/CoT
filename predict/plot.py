#!/usr/bin/env python
"""4.1절 그림: step probe AUC / status probe accuracy 를 test 에피소드의 성공/실패로 갈라 그린다.

입력은 probing.py 가 run 폴더마다 저장한 test_pred.parquet (test 행 단위 예측) 두 개 — step run 하나, status run 하나.
학습·재평가는 하지 않는다.

지표는 seed 마다 계산한 뒤 seed 평균, 오차막대 = seed 간 표준편차 (ddof=1).
    step probe:   스텝 k 구간의 값 = 스텝 k 타깃 분류기의 one-vs-rest AUC. 파랑 = 성공 에피소드 행만,
                  빨강 = 실패 에피소드 행만. 스텝 k 분류기에는 segment == step_k 행이 있는 에피소드만 넣는다
                  (GSM8K: 그 스텝까지 간 에피소드만. BabyAI 는 모두 5 스텝이라 변화 없음).
    status probe: P(성공) ≥ 0.5 판정 accuracy. 파랑 = 성공 행, 빨강 = 실패 행. 두 값의 평균(balanced accuracy)
                  은 CSV 의 bacc 열에만.
    x 축 = Step 1 … N 을 이어 붙임 (answer 구간은 그리지 않음, CSV 에는 있음), 스텝 안은 q = 5 … 95.
    q = 100 은 스텝 폭의 같은 색 수평 점선. test 에피소드 수(n_success / n_failure)는 CSV 에만.

출력 (predict/figures/<dataset>/):
    {step,status}.png / .csv
        CSV 열: dataset, probe, step, q, group, value, err, n_success, n_failure, n_seeds, bacc(status)
    success_rate.png / .csv (--last-run): 스텝 마지막 토큰 status run 의 P(success) 를 성공/실패 test 에피소드로
        나눠 step 별 평균 (오차막대 95% CI, 에피소드 간; 한 에피소드가 여러 seed 의 test 에 들어가면 p 는 seed 평균).
        q 축이 아니라 마지막 토큰 하나만 보는 값이라 --pct 없는 run 만 받는다. 0.5 기준선.
        CSV 열: dataset, group, step, p_mean, ci95, n
    --combine 이름=run … 을 주면 그 run 들의 패널을 이어 붙인 그림 하나를 --combined-out 에 더 저장한다.

Usage:
    python predict/plot.py --dataset plan \\
        --step-run predict/output/plan_step_notitle_pct --status-run predict/output/plan_status_notitle_pct \\
        --last-run predict/output/plan_status_notitle_last_token
    python predict/plot.py --dataset decompose --last-run predict/output/decompose_status_notitle_last_token \\
        --combine gsmplus=predict/output/gsmplus_status_last_token --combined-out predict/figures/success_rate_decompose_gsmplus.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).resolve().parent / "figures"  # <OUT>/<dataset>/ 에 저장 (dataset = 폴더 이름, 자유)
PLOT_Q = (5, 10, 30, 50, 70, 90, 95)                  # 점으로 찍는 q. 100 은 점선, 0 은 안 그림
Q_LINE = 100
LABEL_Q = (5, 50, 95)                                 # 눈금 글자를 찍는 q (전부 찍으면 큰 글씨에서 겹친다)
DDOF = 1
GROUPS = {"success": ("success episodes", "tab:red"), "failure": ("failure episodes", "navy")}
STATUS_OF = {"success": 1, "failure": 0}
PROBES = {"step": ("AUC", "step probe"), "status": ("accuracy", "status probe")}


def seg_order(names) -> list[str]:
    """step_1..N, answer 순 (prompt 는 앞)."""
    return sorted(names, key=lambda t: (0, 0) if t == "prompt" else (2, 0) if t == "answer"
                  else (1, int(t.split("_")[1])))


# ---------------------------------------------------------------- 지표

def metric_step(df: pd.DataFrame) -> pd.DataFrame:
    """스텝 k 타깃 분류기 × seed × q × 성공/실패: 그 status 행만으로 one-vs-rest AUC.
    에피소드는 segment == target 행이 있는 것만 (그 스텝까지 간 에피소드)."""
    rows = []
    for (t, s), d in df.groupby(["target", "seed"], observed=True):
        reached = set(d.loc[d["segment"] == t, "episode"].unique())
        d = d[d["episode"].isin(reached)]
        n_ep = {g: d.loc[d["status"] == STATUS_OF[g], "episode"].nunique() for g in STATUS_OF}
        for q, dq in d.groupby("q"):
            for g, code in STATUS_OF.items():
                m = dq[dq["status"] == code]
                if m["y"].nunique() < 2:
                    continue
                rows.append(dict(probe="step", step=t, seed=s, q=int(q), group=g,
                                 value=float(roc_auc_score(m["y"], m["p"])),
                                 n_success=n_ep["success"], n_failure=n_ep["failure"]))
    return pd.DataFrame(rows)


def metric_status(df: pd.DataFrame) -> pd.DataFrame:
    """status probe: segment(=target) × seed × q × 성공/실패 행의 P(success) ≥ 0.5 accuracy. bacc = 두 값 평균."""
    rows = []
    for (t, s), d in df.groupby(["segment", "seed"], observed=True):
        n_ep = {g: d.loc[d["status"] == STATUS_OF[g], "episode"].nunique() for g in STATUS_OF}
        for q, dq in d.groupby("q"):
            acc = {}
            for g, code in STATUS_OF.items():
                m = dq[dq["status"] == code]
                if len(m) == 0:
                    continue
                acc[g] = float(((m["p"] >= 0.5).astype(int) == m["y"]).mean())
            bacc = float(np.mean(list(acc.values()))) if len(acc) == 2 else np.nan
            for g, v in acc.items():
                rows.append(dict(probe="status", step=t, seed=s, q=int(q), group=g, value=v, bacc=bacc,
                                 n_success=n_ep["success"], n_failure=n_ep["failure"]))
    return pd.DataFrame(rows)



def metric_success_rate(run: Path, dataset: str, max_step: int | None = None) -> pd.DataFrame:
    """마지막 토큰 status run: 에피소드 × step 의 p (seed 평균) → 성공/실패 × step 평균, 95% CI, n. answer 는 뺀다."""
    df = pd.read_parquet(run / "test_pred.parquet", columns=["seed", "q", "episode", "status", "segment", "p"])
    if df["q"].nunique() > 1:
        raise SystemExit(f"{run}: q 가 여러 개 — success rate 는 마지막 토큰 run(--pct 없음) 이어야 한다")
    df = df[df["segment"].astype(str).str.startswith("step_")].copy()
    df["step"] = df["segment"].astype(str).str.split("_").str[1].astype(int)
    if max_step:
        df = df[df["step"] <= max_step]
    ep = df.groupby(["episode", "status", "step"], observed=True)["p"].mean().reset_index()
    rows = []
    for (st, t), d in ep.groupby(["status", "step"]):
        x = d["p"].to_numpy()
        rows.append(dict(dataset=dataset, group="success" if st == 1 else "failure", step=int(t), p_mean=float(x.mean()),
                         ci95=float(1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0, n=len(x)))
    return pd.DataFrame(rows)


def aggregate(m: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """seed 평균 / 표준편차(ddof=DDOF) / 에피소드 수 seed 평균(반올림)."""
    agg = dict(value=("value", "mean"), err=("value", lambda x: float(np.std(x, ddof=DDOF)) if len(x) > 1 else 0.0),
               n_success=("n_success", "mean"), n_failure=("n_failure", "mean"), n_seeds=("value", "size"))
    for extra in ("bacc",):                                 # 그룹 공통 열은 seed 평균만
        if extra in m:
            agg[extra] = (extra, "mean")
    out = m.groupby(["probe", "step", "q", "group"], as_index=False, observed=True).agg(**agg)
    out["n_success"] = out["n_success"].round().astype(int)
    out["n_failure"] = out["n_failure"].round().astype(int)
    out.insert(0, "dataset", dataset)
    out["step"] = pd.Categorical(out["step"], seg_order(out["step"].unique()), ordered=True)
    return out.sort_values(["step", "q", "group"]).reset_index(drop=True)


# ---------------------------------------------------------------- 그림

# 논문용 스타일: 납작한 캔버스, 큰 글씨, 데이터에 맞춘 y 범위, 짧은 제목 "<Dataset> Step Probe".
FS = 18                                               # 축 라벨·스텝 이름 글자 크기 (눈금 q 는 FS−6, 제목 FS+2)
DATASET_NAME = {"plan": "BabyAI Plan", "decompose": "BabyAI Decompose", "gsm8k": "GSM8K", "gsmplus": "GSM-Plus"}
YLIM = {"step": (0.5, 1.03), "status": (0.0, 1.03)}   # 1.0 근처 점·오차막대가 잘리지 않게 위 여유
YTICKS = {"step": (0.5, 0.75, 1.0), "status": (0.0, 0.25, 0.5, 0.75, 1.0)}
TITLE_OF = {"step": "Step Probe", "status": "Status Probe"}


def paper_title(dataset: str, probe: str) -> str:
    ds = Path(dataset).name.split("_")[0]             # plan_nosw → plan
    return f"{DATASET_NAME.get(ds, dataset)} {TITLE_OF[probe]}"


def draw_figure(agg: pd.DataFrame, probe: str, path: Path, title: str, ylim: tuple[float, float] | None = None):
    steps = [t for t in seg_order(agg["step"].unique()) if t != "answer"]      # answer 구간은 그리지 않는다 (CSV 에는 남김)
    w = len(PLOT_Q) + 1                                   # 스텝 한 칸 폭 (+1 = 스텝 사이 간격)
    fig, ax = plt.subplots(figsize=(1.45 * len(steps) + 1.3, 3.2))
    ys = []
    groups = {g: v for g, v in GROUPS.items() if g in set(agg["group"])}
    for g, (name, color) in groups.items():
        for i, t in enumerate(steps):
            d = agg[(agg["step"] == t) & (agg["group"] == g)].set_index("q")
            pts = [(i * w + j, d.loc[q, "value"], d.loc[q, "err"]) for j, q in enumerate(PLOT_Q) if q in d.index]
            if pts:
                ax.errorbar([x for x, _, _ in pts], [v for _, v, _ in pts], yerr=[e for _, _, e in pts],
                            color=color, marker="o", ms=4, lw=2, capsize=2)
                ys += [v - e for _, v, e in pts] + [v + e for _, v, e in pts]
            if Q_LINE in d.index:
                ax.hlines(d.loc[Q_LINE, "value"], i * w - 0.4, i * w + len(PLOT_Q) - 0.6, color=color, ls=":", lw=2)
                ys.append(d.loc[Q_LINE, "value"])
    for i in range(1, len(steps)):
        ax.axvline(i * w - 1, color="gray", lw=0.6, alpha=0.6)
    ax.set_xticks([i * w + j for i in range(len(steps)) for j in range(len(PLOT_Q))])
    ax.set_xticklabels([str(q) if q in LABEL_Q else "" for _ in steps for q in PLOT_Q], fontsize=13, color="dimgray")
    ax.tick_params(axis="x", length=3, color="dimgray")
    for i, t in enumerate(steps):
        ax.annotate(t.replace("step_", "S"), (i * w + (len(PLOT_Q) - 1) / 2, 1), xytext=(0, 4),
                    xycoords=("data", "axes fraction"), textcoords="offset points",
                    ha="center", va="bottom", fontsize=FS - 5)                    # 패널 위쪽 (포인트 단위라 축 높이와 무관)
    ax.set_xlim(-0.7, len(steps) * w - 1.3)
    lo, hi = ylim or YLIM[probe]                          # 데이터셋끼리 같은 범위 (probe 별 고정; --ylim 으로 덮어쓴다)
    ax.set_ylim(lo, hi)
    ax.set_yticks([t for t in YTICKS[probe] if lo - 1e-9 <= t <= hi + 1e-9] if ylim is None
                  else matplotlib.ticker.MaxNLocator(4).tick_values(lo, hi))
    ax.tick_params(axis="y", labelsize=FS - 2)
    ax.set_ylabel(PROBES[probe][0], fontsize=FS)
    ax.set_xlabel("position in step (%)", fontsize=FS - 2, labelpad=6)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], color=c, marker="o", ms=4, lw=2, label=n if g == "all" else n.split()[0])
               for g, (n, c) in groups.items()]
    handles.append(Line2D([], [], color="gray", ls=":", lw=2, label="last token"))
    ax.legend(handles=handles, frameon=False, fontsize=FS - 4, loc="lower center", bbox_to_anchor=(0.5, 1.12),
              ncol=3, handlelength=1.5, columnspacing=1.2)                      # 그림 밖 위 (스텝 이름 위)
    ax.set_title(title, fontsize=FS - 2, pad=58)                                 # 범례와 띄움
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _success_rate_axes(ax, sr: pd.DataFrame, title: str, ylabel: bool):
    SR_FS = 14                                                   # 기본 글씨 크기
    for g, (_, color) in GROUPS.items():
        d = sr[sr["group"] == g].sort_values("step")
        ax.errorbar(d["step"], d["p_mean"], yerr=d["ci95"], color=color, marker="o", ms=5, lw=2.2, capsize=3,
                    label=f"{g} (n={int(d['n'].max())})")
    ax.axhline(0.5, color="gray", ls=":", lw=1.5)
    steps = sorted(sr["step"].unique())
    ax.set_xticks(steps)
    ax.set_xticklabels([f"S{t}" for t in steps], fontsize=SR_FS)
    ax.tick_params(axis="y", labelsize=SR_FS - 1)
    ax.set_ylim(-0.03, 1.03)
    if ylabel:
        ax.set_ylabel("P(success), last token", fontsize=SR_FS)
    ax.legend(frameon=False, fontsize=SR_FS - 2, loc="best")
    ax.set_title(title, fontsize=SR_FS + 2)


def draw_success_rate(sr: pd.DataFrame, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    _success_rate_axes(ax, sr, title, True)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def draw_success_rate_combined(curves: list[tuple[str, pd.DataFrame]], path: Path):
    """여러 데이터셋의 패널을 가로로 이어 붙인 그림 (y 축 공유)."""
    fig, axes = plt.subplots(1, len(curves), figsize=(4.4 * len(curves), 2.6), sharey=True)
    for k, (ax, (name, sr)) in enumerate(zip(np.atleast_1d(axes), curves)):
        _success_rate_axes(ax, sr, DATASET_NAME.get(Path(name).name.split("_")[0], name), k == 0)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    pd.concat([c for _, c in curves]).to_csv(path.with_suffix(".csv"), index=False)
    plt.close(fig)


def cmd_success_rate(a):
    sr = metric_success_rate(a.last_run, a.dataset, a.max_step)
    out = OUT / a.dataset
    sr.to_csv(out / "success_rate.csv", index=False)
    draw_success_rate(sr, out / "success_rate.png", a.title or f"{DATASET_NAME.get(Path(a.dataset).name.split('_')[0], a.dataset)} Status Probe P(success)")
    print(f"saved → {out}/success_rate.png, .csv")
    print(sr.pivot_table(index="step", columns="group", values="p_mean").round(3).to_string())
    if a.combine:
        curves = [(a.dataset, sr)] + [(n, metric_success_rate(Path(r), n, a.max_step)) for n, r in (c.split("=", 1) for c in a.combine)]
        draw_success_rate_combined(curves, a.combined_out)
        print(f"combined → {a.combined_out}")


def cmd_draw(a):
    (OUT / a.dataset).mkdir(parents=True, exist_ok=True)
    if a.last_run and (not a.only or "success_rate" in a.only):
        cmd_success_rate(a)
    runs = [r for r in (a.step_run, a.status_run) if r is not None]
    if not runs:
        return
    df = pd.concat([pd.read_parquet(r / "test_pred.parquet") for r in runs], ignore_index=True)
    for probe, src, fn in (("step", "step", metric_step), ("status", "status", metric_status)):
        if a.only and probe not in a.only:
            continue
        m = fn(df[df["probe"] == src])
        if m.empty:
            print(f"[skip] {probe}: 행 없음")
            continue
        agg = aggregate(m, a.dataset)
        csv, png = OUT / a.dataset / f"{probe}.csv", OUT / a.dataset / f"{probe}.png"
        agg.to_csv(csv, index=False)
        draw_figure(agg, probe, png, a.title or paper_title(a.dataset, probe), a.ylim)
        print(f"saved → {png}, {csv}")
        show = agg[agg["q"].isin((5, 50, 95, 100))].pivot_table(index=["step", "q"], columns="group", values="value", observed=True)
        print(show.round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="figures/<dataset>/ 폴더 이름")
    ap.add_argument("--step-run", type=Path, default=None, help="probing.py --label step run 폴더 (test_pred.parquet). 없으면 step 그림은 건너뛴다")
    ap.add_argument("--status-run", type=Path, default=None, help="probing.py --label status --pct … run 폴더 (status 그림)")
    ap.add_argument("--last-run", type=Path, default=None,
                    help="probing.py --label status run 폴더, --pct 없는 마지막 토큰 run (success_rate 그림)")
    ap.add_argument("--combine", nargs="+", default=None, metavar="NAME=RUN",
                    help="success_rate 패널을 이어 붙일 다른 데이터셋의 마지막 토큰 run (--last-run 과 같이)")
    ap.add_argument("--combined-out", type=Path, default=OUT / "success_rate_combined.png")
    ap.add_argument("--max-step", type=int, default=None, help="success_rate: 이 step 까지만")
    ap.add_argument("--only", nargs="+", choices=tuple(PROBES) + ("success_rate",), default=None,
                    help="이 그림만 그린다 (예: --only status). 기본은 입력이 있는 것 전부")
    ap.add_argument("--title", default=None)
    ap.add_argument("--ylim", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="y 범위 (기본: probe 별 고정 — step 0.5–1, status 0–1)")
    a = ap.parse_args()
    if not any((a.step_run, a.status_run, a.last_run)):
        ap.error("--step-run / --status-run / --last-run 중 하나는 있어야 한다")
    cmd_draw(a)


if __name__ == "__main__":
    main()
