#!/usr/bin/env python
"""3.6 정리용: 평균 하나로 뭉치지 않고 t* 위치별 분포를 그대로 보여주는 그림 3장 + p 값 전체 표.
  Q1 그 전이가 유독 크거나 작은가   t* 전이의 euclid, t* 위치별 상자그림 (실패 / 성공 가짜 t* / 성공 자신의 t*)
                                    + 에피소드 안 차이 (t* 전이 − 나머지 전이 평균, z) 분포
  Q2 방향이 꺾이거나 틀어지는가     t* 전이의 cos (1 − cos), theta (꺾임각), t* 위치별 상자그림
  Q3 무너진 뒤 궤적이 더 돌아가는가 tort_pre, tort_post, theta_post, t* 위치별 상자그림 (실패 / 성공 가짜 t*; tort 는 벡터 캐시가 있는 에피소드만)
상자 = 사분위(25–75 %) + 중앙값, 수염 = 5–95 %. 위치마다 실패 vs 대조 MWU 의 양측 p 를 적는다 (r > 0 이면 실패가 큼).
입력: tstar.py 산출물 (per_episode.csv), table_long.parquet, status probe 예측.
출력: metric/transition/figures/tstar_q{1,2,3}.png, metric/transition/output/tstar_fill.md, tstar_fill_long.csv
Usage: python metric/transition/tstar_fill_fig.py
"""
from __future__ import annotations
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import TRANSITION_OUT, TRANSITION_OUTPUT, DATASET_NAME, COLOR   # noqa: E402
from tstar import mwu_row, wilcoxon_pos                                     # noqa: E402
import tstar_own_ctrl as oc                                                 # noqa: E402

DATASETS = ("plan", "decompose", "gsmplus", "gsm8k")
oc.METRICS = ("euclid", "z_euclid", "cos", "z_cos", "theta", "z_theta")
G3 = (("failure", "failure", COLOR["failure"]), ("s_pseudo", "success, fake t*", COLOR["success"]), ("s_own", "success, own t*", "#f2a9a2"))
G2 = G3[:2]
INK, MUTED = "#222222", "#666666"


def fp(p):
    if p is None or np.isnan(p):
        return "–"
    return "<.001" if p < 1e-3 else f"{p:.3f}".lstrip("0")


def pe_(p):
    s = fp(p)
    return f"p{s}" if s.startswith("<") else f"p={s}"


def boxes(ax, df: pd.DataFrame, col: str, groups, rows: list, dataset: str, question: str):
    """t* 위치별 그룹 상자그림 + 위치마다 실패 vs 대조 p. rows 에 표용 레코드를 쌓는다."""
    ok = df[df.group == "failure"].dropna(subset=[col]).groupby("tstar").size()
    ts = sorted(int(t) for t in ok.index[ok >= 3])                            # 값이 정의되는 t* 만
    w = 0.8 / len(groups)
    tops = []
    for i, t in enumerate(ts):
        d = df[df.tstar == t]
        f = d.loc[d.group == "failure", col].dropna()
        if len(f) < 3:
            continue
        hi = 0
        for j, (g, _, c) in enumerate(groups):
            x = d.loc[d.group == g, col].dropna()
            if len(x) < 3:
                continue
            pos = i + (j - (len(groups) - 1) / 2) * w
            ax.boxplot(x, positions=[pos], widths=w * 0.82, whis=(5, 95), showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=c, edgecolor=c, alpha=0.85), medianprops=dict(color="white", lw=1.6),
                       whiskerprops=dict(color=c, lw=1), capprops=dict(color=c, lw=1))
            if len(x) < 40:                                                   # 표본이 적으면 점도 그대로
                ax.scatter(np.full(len(x), pos) + np.random.default_rng(0).uniform(-w * .25, w * .25, len(x)), x, s=5, color=INK, alpha=.45, zorder=3, lw=0)
            hi = max(hi, float(np.percentile(x, 95)))
        rec = {"question": question, "dataset": dataset, "metric": col.replace("_at", ""), "tstar": t,
               "n_f": int(len(f)), "median_f": float(f.median()), "mean_f": float(f.mean())}
        txt = []
        for g, lab, _ in groups[1:]:
            s = d.loc[d.group == g, col].dropna()
            r = mwu_row(f, s)
            key = "fake" if g == "s_pseudo" else "own"
            rec.update({f"n_{key}": int(len(s)), f"median_{key}": float(s.median()) if len(s) else np.nan,
                        f"mean_{key}": float(s.mean()) if len(s) else np.nan, f"r_{key}": r["r"], f"p_{key}": r["p_two"]})
            txt.append((f"{key} {pe_(r['p_two'])}", r["p_two"] < .05 if not np.isnan(r["p_two"]) else False))
        rows.append(rec)
        tops.append((i, hi, txt))
    lo, hi = ax.get_ylim()
    step = (hi - lo) * 0.075
    for i, h, txt in tops:
        for k, (s, sig) in enumerate(reversed(txt)):
            ax.text(i, h + step * (0.35 + k), s, ha="center", va="bottom", fontsize=7, color=INK if sig else MUTED, fontweight="bold" if sig else "normal")
    ax.set_ylim(lo, hi + step * (len(groups) + 0.4))
    ax.set_xticks(range(len(ts)), [str(t) for t in ts])
    ax.set_xlim(-0.6, len(ts) - 0.4)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def legend(fig, groups):
    fig.legend(handles=[Patch(facecolor=c, edgecolor=c, label=lab) for _, lab, c in groups], loc="upper center", ncol=len(groups), frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.955))


def note(fig, s):
    fig.text(0.5, 0.005, s, ha="center", va="bottom", fontsize=7.5, color=MUTED)


BOXNOTE = "box = 25–75 % with median, whiskers = 5–95 %. p = two-sided Mann–Whitney, failure vs that control at the same t* (bold: p < .05)."


def fig_q1(feats, rows, wrows):
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.6), gridspec_kw=dict(height_ratios=[1.25, 1]))
    for k, ds in enumerate(DATASETS):
        feat, T = feats[ds]
        ax = axes[0, k]
        boxes(ax, feat, "euclid_at", G3, rows, ds, "Q1")
        ax.set_title(f"{DATASET_NAME[ds]} (T={T})", fontsize=11)
        ax.set_xlabel("t* (step where the transition arrives)")
        if k == 0:
            ax.set_ylabel("Euclid distance of the t* transition")
        ax = axes[1, k]                                                       # 에피소드 안 차이 분포 (위치 표준화)
        for j, (g, lab, c) in enumerate(G3):
            d = feat[feat.group == g]
            e = (d["z_euclid_at"] - d["z_euclid_base"]).dropna()
            vp = ax.violinplot(e, positions=[j], widths=0.8, showextrema=False)
            for b in vp["bodies"]:
                b.set_facecolor(c); b.set_edgecolor(c); b.set_alpha(0.75)
            q1, q2, q3 = np.percentile(e, [25, 50, 75])
            ax.vlines(j, q1, q3, color=INK, lw=3)
            ax.scatter([j], [q2], s=22, color="white", edgecolor=INK, zorder=3, lw=0.8)
            w = wilcoxon_pos(e) or {}
            wrows.append({"dataset": ds, "group": lab, "n": int(len(e)), "median": float(q2), "mean": float(e.mean()), "frac_pos": float((e > 0).mean()),
                          "r": w.get("rank_biserial", np.nan), "p": w.get("p_two_sided", np.nan)})
            ax.text(j, ax.get_ylim()[1], f"n={len(e)}\nr={w.get('rank_biserial', np.nan):+.3f}\n{pe_(w.get('p_two_sided', np.nan))}", ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.axhline(0, color=MUTED, lw=0.8, ls=":")
        lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + (hi - lo) * 0.28)
        ax.set_xticks(range(3), [lab.replace(", ", "\n") for _, lab, _ in G3], fontsize=8)
        if k == 0:
            ax.set_ylabel("t* transition − others (z Euclid)")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Q1. Is the t* transition unusually large or small?", fontsize=13, y=0.995)
    legend(fig, G3)
    note(fig, "Top: " + BOXNOTE + "  Bottom: violin = all episodes, bar = 25–75 %, dot = median; r, p = Wilcoxon signed-rank against 0 (r > 0: t* transition larger).")
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    return fig


def fig_q2(feats, rows):
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.6))
    for k, ds in enumerate(DATASETS):
        feat, T = feats[ds]
        for i, (col, ylab) in enumerate((("cos_at", "cosine distance (1 − cos) of the t* transition"), ("theta_at", "turning angle at t* (rad)"))):
            ax = axes[i, k]
            boxes(ax, feat, col, G3, rows, ds, "Q2")
            if i == 0:
                ax.set_title(f"{DATASET_NAME[ds]} (T={T})", fontsize=11)
            ax.set_xlabel("t*")
            if k == 0:
                ax.set_ylabel(ylab)
    fig.suptitle("Q2. Does the direction bend or twist at t*?", fontsize=13, y=0.995)
    legend(fig, G3)
    note(fig, BOXNOTE + "  Turning angle is undefined when t* is the last step.")
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    return fig


def fig_q3(rows):
    cols = (("tort_pre", "tortuosity before t*\n(path length / net displacement)"), ("tort_post", "tortuosity after t*"), ("theta_post", "mean turning angle after t* (rad)"))
    fig, axes = plt.subplots(3, 4, figsize=(17, 10.2))
    for k, ds in enumerate(DATASETS):
        pe = pd.read_csv(TRANSITION_OUTPUT / ds / "tstar" / "per_episode.csv")
        pe["group"] = np.where(pe.status == "failure", "failure", "s_pseudo")
        for i, (col, ylab) in enumerate(cols):
            ax = axes[i, k]
            boxes(ax, pe, col, G2, rows, ds, "Q3")
            if i == 0:
                ax.set_title(f"{DATASET_NAME[ds]} (T={int(pe['T'].iloc[0])})", fontsize=11)
            ax.set_xlabel("t*")
            if k == 0:
                ax.set_ylabel(ylab)
    fig.suptitle("Q3. Does the trajectory wander more after the collapse?", fontsize=13, y=0.997)
    legend(fig, G2)
    note(fig, BOXNOTE + "  Tortuosity needs ≥ 2 transitions in the segment and uses only episodes in the vector cache (subset); dots shown when n < 40.")
    fig.tight_layout(rect=(0, 0.02, 1, 0.955))
    return fig


def md_tables(long: pd.DataFrame, wdf: pd.DataFrame) -> str:
    L = ["# 3.6 t* 위치별 전체 표 (평균으로 뭉치지 않음)", "",
         "p = 실패 vs 대조 Mann–Whitney 양측 p (같은 t* 끼리), r = rank-biserial (> 0 이면 실패가 큼). 가짜 = 성공 (가짜 t*), 자신 = 성공 (자신의 t*).", ""]
    names = {"euclid": "Euclid 거리", "cos": "코사인 거리 (1 − cos)", "theta": "꺾임각 (rad)", "tort_pre": "t* 앞 구간 tortuosity", "tort_post": "t* 뒤 구간 tortuosity", "theta_post": "t* 뒤 평균 꺾임각 (rad)"}
    titles = {"Q1": "1. 그 전이가 유독 크거나 작은가", "Q2": "2. 방향이 꺾이거나 틀어지는가", "Q3": "3. 무너진 뒤 궤적이 더 돌아가는가"}
    f = lambda v, n=2: "–" if pd.isna(v) else f"{v:.{n}f}"                    # noqa: E731
    for q in ("Q1", "Q2", "Q3"):
        L += [f"## {titles[q]}", ""]
        for m in long[long.question == q]["metric"].unique():
            d = long[(long.question == q) & (long.metric == m)]
            nd = 2 if m == "euclid" else 3
            own = "n_own" in d and d["n_own"].notna().any()
            L += [f"**{names[m]}**", ""]
            head = "| 데이터셋 | t* | 실패 n | 실패 중앙값 | 가짜 n | 가짜 중앙값 | r (실패 vs 가짜) | p |"
            sep = "|---|---|---|---|---|---|---|---|"
            if own:
                head += " 자신 n | 자신 중앙값 | r (실패 vs 자신) | p |"; sep += "---|---|---|---|"
            L += [head, sep]
            for r in d.itertuples(index=False):
                row = f"| {DATASET_NAME[r.dataset]} | {r.tstar} | {r.n_f} | {f(r.median_f, nd)} | {r.n_fake} | {f(r.median_fake, nd)} | {f(r.r_fake, 3)} | {fp(r.p_fake)} |"
                if own:
                    row += f" {int(r.n_own)} | {f(r.median_own, nd)} | {f(r.r_own, 3)} | {fp(r.p_own)} |"
                L.append(row)
            L.append("")
        if q == "Q1":
            L += ["**에피소드 안 차이: t* 전이 − 나머지 전이 평균 (위치 표준화 Euclid, z). Wilcoxon, r > 0 이면 t* 전이가 큼**", "",
                  "| 데이터셋 | 집단 | n | 중앙값 | 평균 | 차이 > 0 비율 | r | p |", "|---|---|---|---|---|---|---|---|"]
            kor = {"failure": "실패", "success, fake t*": "성공 (가짜 t*)", "success, own t*": "성공 (자신의 t*)"}
            for r in wdf.itertuples(index=False):
                L.append(f"| {DATASET_NAME[r.dataset]} | {kor[r.group]} | {r.n} | {r.median:+.3f} | {r.mean:+.3f} | {r.frac_pos:.1%} | {r.r:+.3f} | {fp(r.p)} |")
            L.append("")
    return "\n".join(L)


def main():
    feats = {}
    for ds in DATASETS:
        feat, T, _ = oc.build(ds)
        feats[ds] = (feat[feat.group != "s_own_big"], T)
        print(f"[{ds}] built {len(feat)} rows")
    rows, wrows = [], []
    for name, fig in (("tstar_q1", fig_q1(feats, rows, wrows)), ("tstar_q2", fig_q2(feats, rows)), ("tstar_q3", fig_q3(rows))):
        p = TRANSITION_OUT / f"{name}.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        print(f"saved → {p}")
    long, wdf = pd.DataFrame(rows), pd.DataFrame(wrows)
    long.to_csv(TRANSITION_OUTPUT / "tstar_fill_long.csv", index=False)
    md = md_tables(long, wdf)
    (TRANSITION_OUTPUT / "tstar_fill.md").write_text(md)
    print(f"saved → {TRANSITION_OUTPUT / 'tstar_fill.md'}")


if __name__ == "__main__":
    main()
