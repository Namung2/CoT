#!/usr/bin/env python
"""3.6 보강: 성공 대조를 두 가지로 (tstar.py 산출물 + table_long + probe 예측으로 다시 계산).
  대조 1  성공 (가짜 t*)   같은 T 의 실패 t* 분포에서 뽑은 위치 — 위치만 맞춘 대조 (per_episode.csv 의 tstar).
  대조 2  성공 (자신의 t*) 성공 에피소드 자신의 P(성공) 최대 낙폭 step — 급락까지 맞춘 대조 (per_episode.csv 의 tstar_own).
          낙폭이 없는(P 가 계속 오르는) 성공 에피소드는 빠진다.
  대조 2b 대조 2 중 낙폭이 실패 낙폭 중앙값 이상인 에피소드만 — 낙폭 크기까지 맞춘 민감도 분석.
  표 A  집단별 within: t* 전이(t*−1 → t*) vs 같은 에피소드의 나머지 전이 (Wilcoxon, r > 0 이면 t* 전이가 큼).
  표 B  t* 전이 값의 between: 실패 vs 각 대조 (MWU, r > 0 이면 실패가 큼). z 는 위치 효과 제거판.
  표 C  t* 값별 between (raw euclid): 실패 vs 대조 1 / 대조 2.
  표 D  낙폭 크기 (P_{t*−1} − P_{t*}) 분포.
출력: metric/transition/output/<dataset>/tstar/own_ctrl_{within,between,by_tstar,drop}.csv, metric/transition/output/tstar_own_ctrl.md
Usage: python metric/transition/tstar_own_ctrl.py --dataset plan decompose gsmplus gsm8k
"""
from __future__ import annotations
import argparse
from datetime import datetime
import numpy as np, pandas as pd
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import TRANSITION_OUTPUT, DATASET_NAME            # noqa: E402
from tstar import add_share_and_z, wilcoxon_pos, mwu_row, find_pred, load_status_pred, p_matrix   # noqa: E402

METRICS = ("euclid", "z_euclid", "cos", "z_cos")
GROUPS = (("failure", "실패"), ("s_pseudo", "성공 (가짜 t*)"), ("s_own", "성공 (자신의 t*)"), ("s_own_big", "성공 (자신의 t*, 낙폭 ≥ 실패 중앙값)"))


def st(p):
    return "" if p is None or np.isnan(p) else "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < .05 else ""


def fp(p):
    return "" if p is None or np.isnan(p) else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def build(dataset: str):
    """group 별 (episode, tstar) 지정 → 에피소드별 at / base 값. 반환 feat (group, episode, tstar, drop, <m>_at, <m>_base)."""
    pe = pd.read_csv(TRANSITION_OUTPUT / dataset / "tstar" / "per_episode.csv")
    pe["episode"] = pe["episode"].astype(str)
    T = int(pe["T"].iloc[0])
    long = pd.read_parquet(TRANSITION_OUTPUT / dataset / "table_long.parquet")
    long["episode"] = long["episode"].astype(str)
    sub, _ = add_share_and_z(long[(long.is_test == 1) & (long["T"] == T)])      # tstar.py 와 같은 모집단에서 z
    P = p_matrix(load_status_pred(find_pred(dataset, None)))

    F = pe[pe.status == "failure"][["episode", "tstar"]].assign(group="failure")
    S1 = pe[pe.status == "success"][["episode", "tstar"]].assign(group="s_pseudo")
    S2 = pe[(pe.status == "success") & pe.tstar_own.notna()][["episode", "tstar_own"]].rename(columns={"tstar_own": "tstar"}).assign(group="s_own")
    asg = pd.concat([F, S1, S2], ignore_index=True)
    asg["tstar"] = asg["tstar"].astype(int)
    asg["drop"] = [float(P[e][t - 2] - P[e][t - 1]) for e, t in zip(asg.episode, asg.tstar)]   # > 0 이면 떨어짐
    thr = float(asg.loc[asg.group == "failure", "drop"].median())
    big = asg[(asg.group == "s_own") & (asg["drop"] >= thr)].assign(group="s_own_big")
    asg = pd.concat([asg, big], ignore_index=True)

    al = sub.merge(asg, on="episode")
    al["tau"] = al["pos"] + 1 - al["tstar"]
    key = ["group", "episode"]
    at = al[al.tau == 0].groupby(key)[list(METRICS)].mean().add_suffix("_at")
    base = al[al.tau != 0].groupby(key)[list(METRICS)].mean().add_suffix("_base")
    feat = asg.set_index(key).join(at).join(base).reset_index()
    return feat, T, thr


def within(feat: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in METRICS:
        for g, name in GROUPS:
            d = feat[feat.group == g]
            e = (d[f"{m}_at"] - d[f"{m}_base"]).dropna()
            w = wilcoxon_pos(e) or {}
            am, bm = float(d.loc[e.index, f"{m}_at"].mean()) if len(e) else np.nan, float(d.loc[e.index, f"{m}_base"].mean()) if len(e) else np.nan
            diff = am - bm if m.startswith("z_") else (am - bm) / bm * 100
            rows.append({"metric": m, "group": name, "n": int(len(e)), "at": am, "base": bm, "diff": diff,
                         "r": w.get("rank_biserial", np.nan), "p": w.get("p_two_sided", np.nan)})
    return pd.DataFrame(rows)


def between(feat: pd.DataFrame) -> pd.DataFrame:
    rows = []
    f = feat[feat.group == "failure"]
    for m in METRICS:
        for g, name in GROUPS[1:]:
            s = feat[feat.group == g]
            r = mwu_row(f[f"{m}_at"], s[f"{m}_at"])
            rows.append({"metric": m, "control": name, "n_f": r["n_f"], "n_s": r["n_s"], "mean_f": r["mean_f"], "mean_s": r["mean_s"],
                         "r": r["r"], "p": r["p_two"]})
    return pd.DataFrame(rows)


def by_tstar(feat: pd.DataFrame, m: str = "euclid") -> pd.DataFrame:
    rows = []
    for t, d in feat.groupby("tstar"):
        f = d[d.group == "failure"][f"{m}_at"]
        rec = {"tstar": int(t), "n_f": int(f.notna().sum()), "mean_f": float(f.mean())}
        for g in ("s_pseudo", "s_own"):
            s = d[d.group == g][f"{m}_at"]
            r = mwu_row(f, s)
            rec.update({f"n_{g}": int(s.notna().sum()), f"mean_{g}": float(s.mean()), f"r_{g}": r["r"], f"p_{g}": r["p_two"]})
        rows.append(rec)
    return pd.DataFrame(rows)


def drops(feat: pd.DataFrame) -> pd.DataFrame:
    q = feat.groupby("group")["drop"].describe(percentiles=[.25, .5, .75])[["count", "mean", "25%", "50%", "75%"]]
    return q.reindex([g for g, _ in GROUPS]).rename(index=dict(GROUPS)).reset_index()


def report(dataset: str) -> str:
    feat, T, thr = build(dataset)
    w, b, bt, dr = within(feat), between(feat), by_tstar(feat), drops(feat)
    d = TRANSITION_OUTPUT / dataset / "tstar"
    for name, df in (("within", w), ("between", b), ("by_tstar", bt), ("drop", dr)):
        df.assign(dataset=dataset).to_csv(d / f"own_ctrl_{name}.csv", index=False)
    L = [f"## {DATASET_NAME.get(dataset, dataset)} — T = {T}", "",
         "**표 A. within: t* 전이 vs 같은 에피소드의 나머지 전이**", "",
         "| 지표 | 집단 | n | t* 쪽 | 비교 쪽 | 차이 | r | p |", "|---|---|---|---|---|---|---|---|"]
    for r in w.itertuples(index=False):
        diff = f"{r.diff:+.3f}" if r.metric.startswith("z_") else f"{r.diff:+.1f} %"
        L.append(f"| {r.metric} | {r.group} | {r.n} | {r.at:.3f} | {r.base:.3f} | {diff} | {r.r:+.3f}{st(r.p)} | {fp(r.p)} |")
    L += ["", "**표 B. between: t* 전이 값, 실패 vs 대조 (r > 0 이면 실패가 큼)**", "",
          "| 지표 | 대조 | 실패 n | 대조 n | 실패 평균 | 대조 평균 | r | p |", "|---|---|---|---|---|---|---|---|"]
    for r in b.itertuples(index=False):
        L.append(f"| {r.metric} | {r.control} | {r.n_f} | {r.n_s} | {r.mean_f:.3f} | {r.mean_s:.3f} | {r.r:+.3f}{st(r.p)} | {fp(r.p)} |")
    L += ["", "**표 C. t* 값별 between (raw euclid, 같은 t* 끼리라 위치가 같다)**", "",
          "| t* | 실패 n | 실패 평균 | 가짜 n | 가짜 평균 | 실패 vs 가짜 r | 자신 n | 자신 평균 | 실패 vs 자신 r |", "|---|---|---|---|---|---|---|---|---|"]
    for r in bt.itertuples(index=False):
        L.append(f"| {r.tstar} | {r.n_f} | {r.mean_f:.2f} | {r.n_s_pseudo} | {r.mean_s_pseudo:.2f} | {r.r_s_pseudo:+.3f}{st(r.p_s_pseudo)} "
                 f"| {r.n_s_own} | {r.mean_s_own:.2f} | {r.r_s_own:+.3f}{st(r.p_s_own)} |")
    L += ["", f"**표 D. 낙폭 P(t*−1) − P(t*)** (실패 중앙값 = {thr:.4f})", "", "| 집단 | n | 평균 | 25% | 중앙값 | 75% |", "|---|---|---|---|---|---|"]
    for g, n, mean, q1, q2, q3 in dr.itertuples(index=False, name=None):
        L.append(f"| {g} | {int(n)} | {mean:.4f} | {q1:.4f} | {q2:.4f} | {q3:.4f} |")
    return "\n".join(L + [""])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", nargs="+", required=True)
    a = ap.parse_args()
    md = "\n".join([f"# 3.6 보강: 성공 대조 두 가지 ({datetime.now():%Y-%m-%d})", "",
                    "- 성공 (가짜 t*): 실패 t* 분포에서 뽑은 위치 — 위치만 맞춘 대조", "- 성공 (자신의 t*): 자기 P(성공) 최대 낙폭 step — 급락까지 맞춘 대조",
                    "- raw 는 원 값, z_ 는 같은 (T, pos) 전체 에피소드로 표준화한 값. * <.05 ** <.01 *** <.001 (양측)", ""] + [report(ds) for ds in a.dataset])
    p = TRANSITION_OUTPUT / "tstar_own_ctrl.md"
    p.write_text(md)
    print(md)
    print(f"\nsaved → {p}")


if __name__ == "__main__":
    main()
