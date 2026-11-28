#!/usr/bin/env python
"""3.6 결과 요약 그림·표: 세 질문별 효과 크기 r.
 Q1 그 전이가 유독 크거나 작은가 (z_euclid, z_share)        — within.csv: 실패 안 t* vs 나머지 (Wilcoxon r), 성공 가짜 t* 대조
 Q2 방향이 꺾이거나 틀어지는가 (z_cos, z_align, z_theta)    — 같음
 Q3 무너진 뒤 궤적이 더 돌아가는가 (tort_post, tort_pre, theta_post) — prepost.csv: 실패 vs 성공(가짜 t*) MWU r
출력: metric/transition/figures/tstar_results.png, metric/transition/output/tstar_results.md
Usage: python metric/transition/tstar_results_fig.py --dataset plan decompose gsmplus gsm8k
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib.font_manager as _fm
_ko = [n for n in ("Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic") if any(f.name == n for f in _fm.fontManager.ttflist)]
plt.rcParams["font.family"] = (_ko[0] if _ko else "DejaVu Sans"); plt.rcParams["axes.unicode_minus"] = False   # 한글 라벨
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import TRANSITION_OUT, TRANSITION_OUTPUT, DATASET_NAME, COLOR   # noqa: E402

Q = [("그 전이가 유독 크거나 작은가", ["z_euclid"], "within"),
     ("방향이 꺾이거나 틀어지는가", ["z_cos", "z_theta"], "within"),
     ("무너진 뒤 궤적이 더 돌아가는가", ["tort_post", "tort_pre", "theta_post"], "prepost")]
SHORT = {"z_euclid": "euclid", "z_share": "share", "z_cos": "cos", "z_align": "align", "z_theta": "theta",
         "tort_post": "tort post", "tort_pre": "tort pre", "theta_post": "θ post"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", required=True)
    a = ap.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.42 * len(a.dataset) * 3 + 1.6), sharex=True)
    md = ["| 질문 | 데이터셋 | 지표 | 실패 n | 실패 t* 쪽 | 실패 비교 쪽 | 실패 차이 | 실패 r (z) | 대조 n | 대조 t* 쪽 | 대조 비교 쪽 | 대조 차이 | 대조 r (z) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    def pct(a, b):
        return f"{(a - b) / b * 100:+.1f} %" if b else "–"
    for ax, (title, mets, src) in zip(axes, Q):
        labels, y = [], 0
        for ds in a.dataset:
            d = TRANSITION_OUTPUT / ds / "tstar"
            w = pd.read_csv(d / ("within.csv" if src == "within" else "prepost.csv"))
            for m in mets:
                if src == "within":
                    f = w[(w.metric == m) & (w.group == "failure")].iloc[0]
                    c = w[(w.metric == m) & (w.group == "success_pseudo")].iloc[0]
                    rf, sf, nf, rc, sc = f.r, f.stars if isinstance(f.stars, str) else "", int(f.n), c.r, c.stars if isinstance(c.stars, str) else ""
                    ax.plot(rc, y, "o", mfc="none", mec=COLOR["success"], ms=6)
                    rm = m[2:] if m.startswith("z_") else m                      # 실제값은 raw 지표 평균으로
                    fr = w[(w.metric == rm) & (w.group == "failure")].iloc[0]
                    cr = w[(w.metric == rm) & (w.group == "success_pseudo")].iloc[0]
                    vals = (f"{fr.at_mean:.3f} | {fr.base_mean:.3f} | {pct(fr.at_mean, fr.base_mean)} | {rf:+.2f}{sf} | {int(c.n)} | "
                            f"{cr.at_mean:.3f} | {cr.base_mean:.3f} | {pct(cr.at_mean, cr.base_mean)} | {rc:+.2f}{sc}")
                else:                                                       # prepost: 실패 평균 vs 성공 평균 (between)
                    f = w[w.metric == m].iloc[0]
                    rf, sf, nf = f.r, f.stars if isinstance(f.stars, str) else "", int(f.n_f)
                    vals = f"{f.mean_f:.3f} | (성공) {f.mean_s:.3f} | {pct(f.mean_f, f.mean_s)} | {rf:+.2f}{sf} | {int(f.n_s)} | – | – | – | –"
                ax.plot(rf, y, "o", color=COLOR["failure"], ms=6)
                if sf:
                    ax.text(0.31, y, sf, va="center", ha="left", fontsize=8)
                labels.append(f"{DATASET_NAME.get(ds, ds).replace('BabyAI ', '')} · {SHORT[m]}")
                md.append(f"| {title} | {DATASET_NAME.get(ds, ds)} | {SHORT[m]} | {nf} | {vals} |")
                y += 1
            ax.axhline(y - 0.5, color="lightgray", lw=0.6)
        ax.axvline(0, color="gray", lw=0.8)
        ax.axvspan(-0.1, 0.1, color="lightgray", alpha=0.35, lw=0)
        ax.set_yticks(range(y)); ax.set_yticklabels(labels, fontsize=8); ax.invert_yaxis()
        ax.set_xlim(-0.35, 0.4); ax.set_title(title, fontsize=10); ax.set_xlabel("효과 크기 r")
    axes[0].plot([], [], "o", color=COLOR["failure"], label="실패 (실제 t*)")
    axes[0].plot([], [], "o", mfc="none", mec=COLOR["success"], label="성공 대조 (가짜 t*)")
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle("3.6 실패 위치 t* 에서의 전이 — 회색 띠 |r| < 0.1 (효과 없음 기준), * p<.05 ** <.01 *** <.001", fontsize=9)
    fig.tight_layout()
    p = TRANSITION_OUT / "tstar_results.png"
    fig.savefig(p, dpi=200); plt.close(fig)
    note = ["", "실제값: within 지표(euclid, cos, theta)는 raw 평균, r 은 위치 표준화(z) 값의 Wilcoxon rank-biserial. "
            "t* 쪽 = t*−1→t* 전이, 비교 쪽 = 같은 에피소드의 나머지 전이 평균, 차이 = (t* 쪽 − 비교 쪽)/비교 쪽. "
            "tort/θ post 행은 실패 평균 vs 성공(가짜 t*) 평균의 MWU (between)."]
    (TRANSITION_OUTPUT / "tstar_results.md").write_text("\n".join(md + note))
    print("\n".join(md)); print(f"saved → {p}")


if __name__ == "__main__":
    main()
