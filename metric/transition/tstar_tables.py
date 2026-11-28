#!/usr/bin/env python
"""3.6 결과 표 전부 (원 값 포함): 질문 1~3, 전체(pooled) + t* 위치별, 실패 / 성공 가짜 t* / 성공 자신의 t*.
출력: metric/transition/output/tstar_tables.md
Usage: python metric/transition/tstar_tables.py
"""
import numpy as np, pandas as pd, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import TRANSITION_OUTPUT, DATASET_NAME      # noqa: E402
from tstar import mwu_row, wilcoxon_pos                 # noqa: E402
import tstar_own_ctrl as oc                             # noqa: E402

DS = ("plan", "decompose", "gsmplus", "gsm8k")
oc.METRICS = ("euclid", "z_euclid", "cos", "z_cos", "theta", "z_theta")
GR = (("failure", "실패"), ("s_pseudo", "성공 (가짜 t*)"), ("s_own", "성공 (자신의 t*)"))
NAME = {"euclid": "Euclid 거리", "cos": "코사인 거리 (1 − cos)", "theta": "꺾임각 (rad)",
        "tort_pre": "t* 앞 구간 tortuosity", "tort_post": "t* 뒤 구간 tortuosity", "theta_post": "t* 뒤 평균 꺾임각 (rad)"}


def fp(p):
    return "–" if p is None or np.isnan(p) else ("<.001" if p < 1e-3 else f"{p:.3f}")


def fv(v, nd):
    return "–" if v is None or np.isnan(v) else f"{v:.{nd}f}"


def fr(r):
    return "–" if r is None or np.isnan(r) else f"{r:+.3f}"


def between_tbl(get, groups, nd, strata):
    """strata: [(라벨들, df)] . get(df, g) → 값 Series. 실패 vs 각 대조 MWU."""
    ctrl = groups[1:]
    head = "| 데이터셋 | t* | 실패 n | 실패 평균 | 실패 중앙값 |" + "".join(f" {n} n | 평균 | 중앙값 | r | p |" for _, n in ctrl)
    L = [head, "|" + "---|" * (5 + 5 * len(ctrl))]
    for (ds, t), d in strata:
        f = get(d, "failure").dropna()
        if len(f) < 3:
            continue
        row = f"| {DATASET_NAME[ds]} | {t} | {len(f)} | {fv(f.mean(), nd)} | {fv(f.median(), nd)} |"
        for g, _ in ctrl:
            s = get(d, g).dropna()
            r = mwu_row(f, s)
            row += f" {len(s)} | {fv(s.mean(), nd) if len(s) else '–'} | {fv(s.median(), nd) if len(s) else '–'} | {fr(r['r'])} | {fp(r['p_two'])} |"
        L.append(row)
    return L + [""]


def within_tbl(feats, m, nd):
    L = ["| 데이터셋 | 집단 | n | t* 전이 평균 | 나머지 전이 평균 | 차이 | 차이 % | r (원 값) | p (원 값) | r (z) | p (z) |", "|" + "---|" * 11]
    for ds in DS:
        feat = feats[ds]
        for g, name in GR:
            d = feat[feat.group == g]
            e = (d[f"{m}_at"] - d[f"{m}_base"]).dropna()
            ez = (d[f"z_{m}_at"] - d[f"z_{m}_base"]).dropna()
            a, b = d.loc[e.index, f"{m}_at"].mean(), d.loc[e.index, f"{m}_base"].mean()
            w, wz = wilcoxon_pos(e) or {}, wilcoxon_pos(ez) or {}
            L.append(f"| {DATASET_NAME[ds]} | {name} | {len(e)} | {fv(a, nd)} | {fv(b, nd)} | {a - b:+.{nd}f} | {(a - b) / b * 100:+.1f} % "
                     f"| {fr(w.get('rank_biserial', np.nan))} | {fp(w.get('p_two_sided', np.nan))} | {fr(wz.get('rank_biserial', np.nan))} | {fp(wz.get('p_two_sided', np.nan))} |")
    return L + [""]


def main():
    feats = {}
    for ds in DS:
        f, _, _ = oc.build(ds)
        feats[ds] = f[f.group != "s_own_big"]
    pes = {}
    for ds in DS:
        pe = pd.read_csv(TRANSITION_OUTPUT / ds / "tstar" / "per_episode.csv")
        pe["group"] = np.where(pe.status == "failure", "failure", "s_pseudo")
        pes[ds] = pe
    pooled = lambda src: [((ds, "전체"), src[ds]) for ds in DS]                                              # noqa: E731
    byt = lambda src: [((ds, int(t)), d) for ds in DS for t, d in src[ds].groupby("tstar")]                  # noqa: E731
    L = ["# 3.6 결과 표 (원 값 포함)", "",
         "- 실패 vs 대조: Mann–Whitney U 양측 p, r = rank-biserial (> 0 이면 실패가 큼).",
         "- 문제 안 비교: Wilcoxon signed-rank 양측 p, r > 0 이면 t* 전이가 나머지 전이보다 큼. z = 같은 (T, 위치) 전체 문제로 표준화한 값.",
         "- 가짜 t* = 실패 t* 분포에서 뽑은 위치, 자신의 t* = 성공 문제 자신의 최대 낙폭 step. BabyAI 는 T = 5, GSM 은 T = 4 문제만.", ""]
    for q, title, ms in (("1", "그 전이가 유독 크거나 작은가", ("euclid",)), ("2", "방향이 꺾이거나 틀어지는가", ("cos", "theta"))):
        L += [f"## {q}. {title}", ""]
        for m in ms:
            nd = 2 if m == "euclid" else 3
            get = lambda d, g, m=m: d.loc[d.group == g, f"{m}_at"]                                           # noqa: E731
            getz = lambda d, g, m=m: d.loc[d.group == g, f"z_{m}_at"]                                        # noqa: E731
            L += [f"### {NAME[m]}", "", f"**{q}-{m}-A. t* 전이 값, 실패 vs 성공 — 전체 (원 값)**", ""] + between_tbl(get, GR, nd, pooled(feats))
            L += [f"**{q}-{m}-B. 같은 비교, 위치 표준화 값 (z) — 전체**", ""] + between_tbl(getz, GR, 3, pooled(feats))
            L += [f"**{q}-{m}-C. t* 전이 값, 실패 vs 성공 — t* 위치별 (원 값)**", ""] + between_tbl(get, GR, nd, byt(feats))
            L += [f"**{q}-{m}-D. 문제 안에서 t* 전이 vs 나머지 전이**", ""] + within_tbl(feats, m, nd)
    L += ["## 3. 무너진 뒤 궤적이 더 돌아가는가", "", "tortuosity = 구간 경로 길이 / 순변위. 구간에 전이가 2개 이상이고 벡터 캐시에 있는 문제만 (일부). 대조는 가짜 t* 만.", ""]
    for m in ("tort_pre", "tort_post", "theta_post"):
        get = lambda d, g, m=m: d.loc[d.group == g, m]                                                       # noqa: E731
        L += [f"### {NAME[m]}", "", f"**3-{m}-A. 전체**", ""] + between_tbl(get, GR[:2], 3, pooled(pes))
        L += [f"**3-{m}-B. t* 위치별**", ""] + between_tbl(get, GR[:2], 3, byt(pes))
    p = TRANSITION_OUTPUT / "tstar_tables.md"
    p.write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
