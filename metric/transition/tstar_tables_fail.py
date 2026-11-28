#!/usr/bin/env python
"""3.6 결과 표, 실패 문제만: t* 전이 vs 같은 문제의 나머지 전이 (전체 + t* 위치별), t* 앞/뒤 구간 지표 기술통계.
출력: metric/transition/output/tstar_tables_fail.md
Usage: python metric/transition/tstar_tables_fail.py
"""
import numpy as np, pandas as pd, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import TRANSITION_OUTPUT, DATASET_NAME      # noqa: E402
from tstar import wilcoxon_pos                          # noqa: E402
import tstar_own_ctrl as oc                             # noqa: E402

DS = ("plan", "decompose", "gsmplus", "gsm8k")
oc.METRICS = ("euclid", "z_euclid", "cos", "z_cos", "theta", "z_theta")
NAME = {"euclid": "Euclid 거리", "cos": "코사인 거리 (1 − cos)", "theta": "꺾임각 (rad)",
        "tort_pre": "t* 앞 구간 tortuosity", "tort_post": "t* 뒤 구간 tortuosity", "theta_pre": "t* 앞 평균 꺾임각 (rad)", "theta_post": "t* 뒤 평균 꺾임각 (rad)"}
fp = lambda p: "–" if p is None or np.isnan(p) else ("<.001" if p < 1e-3 else f"{p:.3f}")      # noqa: E731
fr = lambda r: "–" if r is None or np.isnan(r) else f"{r:+.3f}"                                # noqa: E731


def within(feats, m, nd):
    L = ["| 데이터셋 | t* | n | t* 전이 평균 | t* 전이 중앙값 | 나머지 전이 평균 | 나머지 전이 중앙값 | 차이 (평균) | 차이 % | t* 전이가 더 큰 문제 비율 | r (원 값) | p (원 값) | r (z) | p (z) |",
         "|" + "---|" * 14]
    for ds in DS:
        F = feats[ds]
        for t, d in [("전체", F)] + [(int(t), d) for t, d in F.groupby("tstar")]:
            e = (d[f"{m}_at"] - d[f"{m}_base"]).dropna()
            if len(e) < 5:
                continue
            ez = (d[f"z_{m}_at"] - d[f"z_{m}_base"]).dropna()
            a, b = d.loc[e.index, f"{m}_at"], d.loc[e.index, f"{m}_base"]
            w, wz = wilcoxon_pos(e) or {}, wilcoxon_pos(ez) or {}
            L.append(f"| {DATASET_NAME[ds]} | {t} | {len(e)} | {a.mean():.{nd}f} | {a.median():.{nd}f} | {b.mean():.{nd}f} | {b.median():.{nd}f} "
                     f"| {a.mean() - b.mean():+.{nd}f} | {(a.mean() - b.mean()) / b.mean() * 100:+.1f} % | {(e > 0).mean():.1%} "
                     f"| {fr(w.get('rank_biserial', np.nan))} | {fp(w.get('p_two_sided', np.nan))} | {fr(wz.get('rank_biserial', np.nan))} | {fp(wz.get('p_two_sided', np.nan))} |")
    return L + [""]


def desc(pes, m):
    L = ["| 데이터셋 | t* | n | 평균 | 중앙값 | 25 % | 75 % |", "|" + "---|" * 7]
    for ds in DS:
        F = pes[ds]
        for t, d in [("전체", F)] + [(int(t), d) for t, d in F.groupby("tstar")]:
            x = d[m].dropna()
            if len(x) < 3:
                continue
            q1, q3 = np.percentile(x, [25, 75])
            L.append(f"| {DATASET_NAME[ds]} | {t} | {len(x)} | {x.mean():.3f} | {x.median():.3f} | {q1:.3f} | {q3:.3f} |")
    return L + [""]


def paired(pes, a, b):
    """같은 실패 문제 안에서 뒤 구간 − 앞 구간 (둘 다 정의된 문제만)."""
    L = ["| 데이터셋 | n | 앞 평균 | 뒤 평균 | 차이 (뒤 − 앞) | 뒤가 더 큰 문제 비율 | r | p |", "|" + "---|" * 8]
    for ds in DS:
        d = pes[ds].dropna(subset=[a, b])
        if len(d) < 5:
            L.append(f"| {DATASET_NAME[ds]} | {len(d)} | – | – | – | – | – | – |")
            continue
        e = d[b] - d[a]
        w = wilcoxon_pos(e) or {}
        L.append(f"| {DATASET_NAME[ds]} | {len(d)} | {d[a].mean():.3f} | {d[b].mean():.3f} | {e.mean():+.3f} | {(e > 0).mean():.1%} | {fr(w.get('rank_biserial', np.nan))} | {fp(w.get('p_two_sided', np.nan))} |")
    return L + [""]


def main():
    feats, pes = {}, {}
    for ds in DS:
        f, _, _ = oc.build(ds)
        feats[ds] = f[f.group == "failure"]
        pe = pd.read_csv(TRANSITION_OUTPUT / ds / "tstar" / "per_episode.csv")
        pes[ds] = pe[pe.status == "failure"]
    L = ["# 3.6 결과 표 — 실패 문제만", "",
         "- 비교: 같은 문제 안에서 t* 전이 (t*−1 → t*) vs 나머지 전이 평균. Wilcoxon signed-rank 양측 p, r = rank-biserial (> 0 이면 t* 전이가 큼).",
         "- 원 값 = 실제 거리·각도. z = 같은 (T, 위치) 전체 문제로 표준화한 값 (스텝 번호 효과 제거).",
         "- BabyAI 는 T = 5, GSM 은 T = 4 문제만. p 는 보정하지 않은 값.", ""]
    for q, title, ms in (("1", "그 전이가 유독 크거나 작은가", ("euclid",)), ("2", "방향이 꺾이거나 틀어지는가", ("cos", "theta"))):
        L += [f"## {q}. {title}", ""]
        for m in ms:
            L += [f"**{NAME[m]}: t* 전이 vs 나머지 전이**", ""] + within(feats, m, 2 if m == "euclid" else 3)
    L += ["## 3. 무너진 뒤 궤적이 더 돌아가는가", "", "tortuosity = 구간 경로 길이 / 순변위 (구간에 전이 2개 이상, 벡터 캐시에 있는 문제만).", ""]
    for m in ("tort_pre", "tort_post", "theta_pre", "theta_post"):
        L += [f"**{NAME[m]}**", ""] + desc(pes, m)
    L += ["**같은 문제 안에서 t* 앞 vs 뒤: 평균 꺾임각** (앞·뒤 모두 정의되는 T = 5, t* = 3 문제만: 2번째 스텝 꺾임각 vs 4번째 스텝 꺾임각이라 스텝 번호 효과가 섞여 있음. tortuosity 는 앞·뒤가 함께 정의되는 문제가 없어 같은 비교 불가)", ""] + paired(pes, "theta_pre", "theta_post")
    (TRANSITION_OUTPUT / "tstar_tables_fail.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
