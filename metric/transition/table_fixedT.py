#!/usr/bin/env python
"""transition/ 3.5 보고용 표: T 를 하나로 고정하고, 전이 위치별 거리와 궤적 전체 요약지표의 성공/실패 평균·차이·MWU 별표를 데이터셋당 표 하나로 낸다.
입력은 table.py 의 table_long.parquet / table_wide.parquet 뿐이다.

(a) 왜 따로 있나 (교수님 2026-11-16)
    stats.py 는 T 를 층화(가중 평균·층화 Wilcoxon) 해서 GSM 표가 T 마다 갈리고 별표가 없었다. "T 를 하나로 고정하고 (GSM 은 majority, 예: 4),
    데이터셋당 표 하나, 유의성 별표" 가 지시. BabyAI 는 T 가 하나라 결과는 stats.py all 과 같고 별표만 붙는다.
(b) 무엇을 내나
    위치별   pos k (S{k}→S{k+1}) 마다 euclid (기본) 와 cos: n_s, n_f, mean_s, mean_f, diff = f − s, diff_pct, r (rank-biserial, >0 실패가 큼), p (MWU 양측), stars
    요약     L, normD(D), tortuosity, mean_theta, sum_theta: 같은 열.
    별표     * < .05, ** < .01, *** < .001 (양측). sig = common 규칙 (p < .05 and |r| ≥ .1) 도 열로.
    모집단   --subset all (기본, 표 전체) | test (is_test == 1, tstar.py 와 같은 모집단).

산출물 (metric/transition/output/<dataset>/fixedT/)
    position_T<k>[_test].csv, summary_T<k>[_test].csv, tables_T<k>[_test].md (정리글에 붙일 markdown 표 두 개)
    metric/transition/output/fixedT_tables[_each][_test].md   돌린 데이터셋 전부 모은 markdown (--T each 는 _each 로 따로)
    그림 metric/transition/figures/<dataset>/position_T<k>[_test].png   위치별 euclid 성공/실패 평균 ± 95 % CI, 별표

Usage (레포 루트, cot_llm313. CPU, 수 초)
    python metric/transition/table_fixedT.py --dataset plan decompose gsmplus gsm8k
    python metric/transition/table_fixedT.py --dataset gsmplus --T 5          # 대안 T
    python metric/transition/table_fixedT.py --dataset gsmplus gsm8k --T each  # 실패 ≥ --min-fail 인 T 전부 (T 고르기용)
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import TRANSITION_OUT, TRANSITION_OUTPUT, DATASET_NAME, COLOR, mwu   # noqa: E402

DEFAULT_T = {"plan": 5, "decompose": 5, "gsm8k": 4, "gsmplus": 4}
POS_METRICS = ("euclid", "cos")
SUMMARY = ("L", "normD", "tortuosity", "mean_theta", "sum_theta")
LABEL = {"euclid": "Euclid", "cos": "cos dist", "L": "L (총 이동거리)", "normD": "D (직선거리)", "tortuosity": "tortuosity = L/D",
         "mean_theta": "mean θ", "sum_theta": "sum θ"}


def stars(p) -> str:
    if p is None or np.isnan(p):
        return ""
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else ""


def row(name: str, f, s) -> dict:
    r = mwu(f, s)
    if r is None:
        return {"metric": name, "n_s": int(np.isfinite(np.asarray(s, float)).sum()), "n_f": int(np.isfinite(np.asarray(f, float)).sum()),
                "mean_s": np.nan, "mean_f": np.nan, "diff": np.nan, "diff_pct": np.nan, "r": np.nan, "p": np.nan, "stars": "", "sig": False}
    d = r["mean_f"] - r["mean_s"]
    return {"metric": name, "n_s": r["n_s"], "n_f": r["n_f"], "mean_s": r["mean_s"], "mean_f": r["mean_f"], "diff": d,
            "diff_pct": 100 * d / r["mean_s"] if r["mean_s"] else np.nan, "r": r["rank_biserial"], "p": r["p_two_sided"],
            "stars": stars(r["p_two_sided"]), "sig": r["sig"]}


def md_table(df: pd.DataFrame, title: str) -> str:
    lines = [f"**{title}**", "", "| 지표 | n 성공 / 실패 | 성공 평균 | 실패 평균 | 차이 (실패 − 성공) | r | p |", "|---|---|---|---|---|---|---|"]
    for r in df.itertuples(index=False):
        if np.isnan(r.mean_s) or np.isnan(r.mean_f):                   # T=2 의 θ 처럼 정의 안 되는 지표
            lines.append(f"| {r.label} | {r.n_s} / {r.n_f} | – | – | – | – | – |")
            continue
        p = "" if np.isnan(r.p) else (f"{r.p:.1e}" if r.p < 1e-3 else f"{r.p:.3f}")
        lines.append(f"| {r.label} | {r.n_s} / {r.n_f} | {r.mean_s:.3f} | {r.mean_f:.3f} | {r.diff:+.3f} ({r.diff_pct:+.1f} %) {r.stars} | {r.r:+.3f} | {p} |")
    return "\n".join(lines)


def draw(pos: pd.DataFrame, long: pd.DataFrame, dataset: str, T, path: Path):
    e = pos[pos.kind == "euclid"]
    k = e["pos"].to_numpy(int)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for st, code, dx in (("success", 1, -0.17), ("failure", 0, 0.17)):
        g = long[long.status == code].groupby("pos")["euclid"]
        m, sd, n = g.mean().reindex(k), g.std(ddof=1).reindex(k), g.count().reindex(k)
        ax.bar(k + dx, m, width=0.34, yerr=1.96 * sd / np.sqrt(n), capsize=3, color=COLOR[st], label=st, alpha=0.9)
    top = max(long.groupby("pos")["euclid"].mean().max() * 1.12, 1)
    for r in e.itertuples(index=False):
        if r.stars:
            ax.text(r.pos, top * 0.98, r.stars, ha="center", va="top", fontsize=9)
    ax.set_ylim(0, top * 1.02)
    ax.set_xticks(k)
    ax.set_xticklabels([f"S{i}→S{i + 1}" for i in k], fontsize=8)
    ax.set_ylabel("Euclid")
    ax.set_title(f"{DATASET_NAME.get(dataset, dataset)} (T={T})", fontsize=10)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run(dataset: str, T, subset: str) -> tuple[str, dict]:
    long = pd.read_parquet(TRANSITION_OUTPUT / dataset / "table_long.parquet")
    wide = pd.read_parquet(TRANSITION_OUTPUT / dataset / "table_wide.parquet")
    if subset == "test":
        long, wide = long[long.is_test == 1], wide[wide.is_test == 1]
    long, wide = long[long["T"] == int(T)], wide[wide["T"] == int(T)]
    sfx = f"T{T}" + ("_test" if subset == "test" else "")
    out = TRANSITION_OUTPUT / dataset / "fixedT"
    out.mkdir(parents=True, exist_ok=True)

    prow = []
    for m in POS_METRICS:
        for pos, d in long.groupby("pos"):
            r = row(f"S{pos}→S{pos + 1}", d.loc[d.status == 0, m], d.loc[d.status == 1, m])
            prow.append({"dataset": dataset, "T": T, "subset": subset, "kind": m, "pos": int(pos), **r})
    pos_df = pd.DataFrame(prow)
    pos_df.to_csv(out / f"position_{sfx}.csv", index=False)

    srow = [{"dataset": dataset, "T": T, "subset": subset, **row(m, wide.loc[wide.status == 0, m], wide.loc[wide.status == 1, m])} for m in SUMMARY]
    sum_df = pd.DataFrame(srow)
    sum_df.to_csv(out / f"summary_{sfx}.csv", index=False)

    n_s, n_f = int((wide.status == 1).sum()), int((wide.status == 0).sum())
    head = f"### {DATASET_NAME.get(dataset, dataset)} — T = {T} 고정, {subset} (성공 {n_s} / 실패 {n_f} 에피소드)\n"
    parts = [head]
    for m in POS_METRICS:
        e = pos_df[pos_df.kind == m].assign(label=lambda d: d["metric"])
        parts.append(md_table(e, f"전이 위치별 {LABEL[m]} (k → k+1)"))
        parts.append("")
    parts.append(md_table(sum_df.assign(label=lambda d: d["metric"].map(LABEL)), "궤적 전체 요약 지표"))
    parts.append("\n별표: * p < .05, ** p < .01, *** p < .001 (MWU 양측). r = rank-biserial (> 0 이면 실패가 큼).\n")
    md = "\n".join(parts)
    (out / f"tables_{sfx}.md").write_text(md)
    draw(pos_df, long, dataset, T, TRANSITION_OUT / dataset / f"position_{sfx}.png")
    print(md)
    return md, {"dataset": dataset, "T": T, "subset": subset, "n_s": n_s, "n_f": n_f}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", nargs="+", required=True, choices=list(DEFAULT_T))
    ap.add_argument("--T", default=None, help="고정할 T (기본 DEFAULT_T) 또는 each")
    ap.add_argument("--subset", default="all", choices=["all", "test"])
    ap.add_argument("--min-fail", type=int, default=20, help="--T each 에서 실패가 이보다 적은 T 는 건너뜀")
    a = ap.parse_args()

    mds, meta = [], []
    for ds in a.dataset:
        if a.T == "each":
            wide = pd.read_parquet(TRANSITION_OUTPUT / ds / "table_wide.parquet", columns=["status", "is_test", "T"])
            if a.subset == "test":
                wide = wide[wide.is_test == 1]
            Ts = [int(t) for t, g in wide.groupby("T") if int((g.status == 0).sum()) >= a.min_fail]
        else:
            Ts = [int(a.T) if a.T is not None else DEFAULT_T[ds]]
        for T in Ts:
            md, m = run(ds, T, a.subset)
            mds.append(md)
            meta.append(m)
    name = "fixedT_tables" + ("_each" if a.T == "each" else "") + ("_test" if a.subset == "test" else "") + ".md"
    p = TRANSITION_OUTPUT / name
    p.write_text(f"# 3.5 T 고정 표 ({datetime.now():%Y-%m-%d})\n\n" + "\n\n".join(mds))
    json.dump(meta, open(p.with_suffix(".json"), "w"), indent=1, ensure_ascii=False)
    print(f"\nsaved → {p}")


if __name__ == "__main__":
    main()
