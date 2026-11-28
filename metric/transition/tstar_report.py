#!/usr/bin/env python
"""3.6 보고용 표 (tstar.py 산출물 + table_long 으로 다시 계산).
  표 1  지표마다 t* 쪽 평균 / 비교 쪽(같은 에피소드의 나머지 전이) 평균 / 차이(%) / r / p — 실패와 성공 대조를 같은 형식으로.
        τ = 0 (t*−1 → t*) 과 τ = +1 (t* → t*+1) 둘 다.
  표 2  t* 값별로 나눈 표: τ=0 euclid·cos 를 t* 마다 (실패 within, 성공 대조 within, 그리고 같은 t* 의 실패 vs 성공 between).
  맨 위에 지표 정의 한 줄씩.
입력: metric/transition/output/<dataset>/tstar/per_episode.csv (t*), metric/transition/output/<dataset>/table_long.parquet
출력: metric/transition/output/<dataset>/tstar/report.md, metric/transition/output/tstar_report.md (전체 묶음)
Usage: python metric/transition/tstar_report.py --dataset plan decompose gsmplus gsm8k
"""
from __future__ import annotations
import argparse
from datetime import datetime
import numpy as np, pandas as pd
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import TRANSITION_OUTPUT, DATASET_NAME            # noqa: E402
from tstar import add_share_and_z, wilcoxon_pos, mwu_row, RAW_METRICS   # noqa: E402

DEFS = [
    ("t*", "실패 에피소드에서 status probe 의 P(성공) 이 직전 step 보다 가장 크게 떨어진 step (argmin_t P_t − P_{t−1}, t = 2..T). 성공 에피소드는 같은 T 의 실패 t* 분포에서 뽑은 가짜 t*."),
    ("τ", "전이 k→k+1 의 도착 step 기준 상대 위치, τ = (k+1) − t*.  τ=0 은 t*−1→t* 전이, τ=+1 은 t*→t*+1 전이."),
    ("euclid", "‖v_{k+1} − v_k‖₂, 인접 step 마지막 토큰 hidden state 사이 Euclid 거리 (이동량)."),
    ("share", "euclid / L, L = 그 에피소드 전 전이 euclid 합 (에피소드 크기로 정규화한 이동량)."),
    ("cos", "1 − cos(v_k, v_{k+1}), 두 상태 벡터 사이 코사인 거리 (방향 변화, KSC 규약)."),
    ("align", "cos(dv_k, D), 변위 dv_k = v_{k+1} − v_k 가 궤적 총변위 D = v_T − v_1 과 같은 방향인 정도."),
    ("theta", "angle(dv_k, dv_{k+1}), 도착 step k+1 에서의 꺾임각 (라디안). 마지막 전이는 정의되지 않음."),
    ("z_*", "같은 (T, pos) 의 test 에피소드 전체(성공·실패 불문) 평균·표준편차로 표준화한 값 (위치 효과 제거)."),
    ("t* 쪽 / 비교 쪽", "t* 쪽 = 해당 τ 전이의 값, 비교 쪽 = 같은 에피소드의 나머지 전이 평균. 차이 = t* 쪽 − 비교 쪽 (raw 는 비교 쪽 대비 %)."),
    ("r, p", "within: Wilcoxon signed-rank (에피소드별 차이), r = rank-biserial (>0 이면 t* 전이가 큼). between: Mann–Whitney U, r > 0 이면 실패가 큼. p 양측. * <.05 ** <.01 *** <.001."),
]
ZM = tuple(f"z_{m}" for m in RAW_METRICS)


def st(p):
    return "" if p is None or np.isnan(p) else "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < .05 else ""


def fmt_p(p):
    return "" if np.isnan(p) else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def load(dataset: str):
    pe = pd.read_csv(TRANSITION_OUTPUT / dataset / "tstar" / "per_episode.csv")
    T = int(pe["T"].iloc[0])
    long = pd.read_parquet(TRANSITION_OUTPUT / dataset / "table_long.parquet")
    long["episode"] = long["episode"].astype(str)
    sub = long[(long.is_test == 1) & (long["T"] == T)]
    sub, _ = add_share_and_z(sub)                                  # tstar.py 와 같은 모집단에서 z
    al = sub.merge(pe[["episode", "status", "tstar"]].rename(columns={"status": "grp"}), on="episode")
    al["tau"] = al["pos"] + 1 - al["tstar"]
    return al, T


def within_rows(al: pd.DataFrame, tau: int, metrics) -> pd.DataFrame:
    rows = []
    has = al[al.tau == tau]["episode"].unique()                     # 그 τ 전이가 있는 에피소드만
    a = al[al.episode.isin(has)]
    at = a[a.tau == tau].groupby("episode")[list(metrics)].mean()
    base = a[a.tau != tau].groupby("episode")[list(metrics)].mean()
    grp = a.drop_duplicates("episode").set_index("episode")["grp"]
    for m in metrics:
        for g, name in (("failure", "실패"), ("success", "성공 대조")):
            idx = grp.index[grp == g]
            x, b = at.loc[at.index.intersection(idx), m], base.loc[base.index.intersection(idx), m]
            j = x.index.intersection(b.index)
            e = (x.loc[j] - b.loc[j]).dropna()
            w = wilcoxon_pos(e) or {}
            am, bm = float(x.loc[e.index].mean()), float(b.loc[e.index].mean())
            diff = (am - bm) / bm * 100 if (not m.startswith("z_") and bm) else am - bm
            rows.append({"tau": tau, "metric": m, "group": name, "n": int(len(e)), "at": am, "base": bm, "diff": diff,
                         "r": w.get("rank_biserial", np.nan), "p": w.get("p_two_sided", np.nan)})
    return pd.DataFrame(rows)


def by_tstar_rows(al: pd.DataFrame, metrics=("euclid", "cos")) -> pd.DataFrame:
    rows = []
    a0 = al[al.tau == 0].set_index("episode")
    base = al[al.tau != 0].groupby("episode")[list(metrics)].mean()
    for m in metrics:
        for t, d in a0.groupby("tstar"):
            rec = {"metric": m, "tstar": int(t)}
            for g, name in (("failure", "f"), ("success", "s")):
                x = d.loc[d.grp == g, m]
                b = base.loc[base.index.intersection(x.index), m]
                j = x.index.intersection(b.index)
                e = (x.loc[j] - b.loc[j]).dropna()
                w = wilcoxon_pos(e) or {}
                rec.update({f"n_{name}": int(len(e)), f"at_{name}": float(x.loc[e.index].mean()) if len(e) else np.nan,
                            f"base_{name}": float(b.loc[e.index].mean()) if len(e) else np.nan,
                            f"r_{name}": w.get("rank_biserial", np.nan), f"p_{name}": w.get("p_two_sided", np.nan)})
            bw = mwu_row(d.loc[d.grp == "failure", m], d.loc[d.grp == "success", m])
            rec.update({"r_between": bw["r"], "p_between": bw["p_two"]})
            rows.append(rec)
    return pd.DataFrame(rows)


def md_within(df: pd.DataFrame, title: str) -> list[str]:
    L = [f"**{title}**", "", "| 지표 | 집단 | n | t* 쪽 평균 | 비교 쪽 평균 | 차이 | r | p |", "|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples(index=False):
        z = r.metric.startswith("z_")
        diff = f"{r.diff:+.3f}" if z else f"{r.diff:+.1f} %"
        L.append(f"| {r.metric} | {r.group} | {r.n} | {r.at:.3f} | {r.base:.3f} | {diff} | {r.r:+.3f}{st(r.p)} | {fmt_p(r.p)} |")
    return L + [""]


def md_bytstar(df: pd.DataFrame) -> list[str]:
    L = ["| 지표 | t* | 실패 n | 실패 t* 쪽 | 실패 비교 쪽 | 실패 차이 | 실패 r | 성공 n | 성공 t* 쪽 | 성공 비교 쪽 | 성공 r | 실패 vs 성공 r (같은 t*) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples(index=False):
        df_ = (r.at_f - r.base_f) / r.base_f * 100 if r.base_f else np.nan
        L.append(f"| {r.metric} | {r.tstar} | {r.n_f} | {r.at_f:.3f} | {r.base_f:.3f} | {df_:+.1f} % | {r.r_f:+.3f}{st(r.p_f)} "
                 f"| {r.n_s} | {r.at_s:.3f} | {r.base_s:.3f} | {r.r_s:+.3f}{st(r.p_s)} | {r.r_between:+.3f}{st(r.p_between)} |")
    return L + [""]


def report(dataset: str) -> str:
    al, T = load(dataset)
    nf, ns = al.drop_duplicates("episode")["grp"].value_counts().reindex(["failure", "success"]).fillna(0).astype(int)
    out = [f"## {DATASET_NAME.get(dataset, dataset)} — T = {T}, 실패 {nf} / 성공 {ns} 에피소드", ""]
    w0 = within_rows(al, 0, RAW_METRICS + ZM)
    w1 = within_rows(al, 1, ("euclid", "cos", "z_euclid", "z_cos"))
    out += md_within(w0, "표 1a. τ = 0 (t*−1 → t*) 전이 vs 같은 에피소드의 나머지 전이")
    out += md_within(w1, "표 1b. τ = +1 (t* → t*+1) 전이 vs 나머지 전이 (euclid, cos)")
    bt = by_tstar_rows(al)
    out += ["**표 2. t* 값별 (τ = 0, raw euclid·cos). 같은 t* 안에서는 절대 위치가 같으므로 실패 vs 성공 between 비교도 깨끗하다**", ""]
    out += md_bytstar(bt)
    d = TRANSITION_OUTPUT / dataset / "tstar"
    w0.assign(dataset=dataset).to_csv(d / "report_within_tau0.csv", index=False)
    w1.assign(dataset=dataset).to_csv(d / "report_within_tau1.csv", index=False)
    bt.assign(dataset=dataset).to_csv(d / "report_by_tstar.csv", index=False)
    md = "\n".join(out)
    (d / "report.md").write_text(md)
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", required=True)
    a = ap.parse_args()
    head = [f"# 3.6 t* 전이 보고표 ({datetime.now():%Y-%m-%d})", "", "**지표 정의**", ""] + [f"- **{k}**: {v}" for k, v in DEFS] + [""]
    body = [report(ds) for ds in a.dataset]
    md = "\n".join(head + body)
    p = TRANSITION_OUTPUT / "tstar_report.md"
    p.write_text(md)
    print(md)
    print(f"\nsaved → {p}")


if __name__ == "__main__":
    main()
