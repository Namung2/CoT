#!/usr/bin/env python
"""지표마다 "어느 스텝에서 성공·실패가 갈리는가" 표: 성공 평균, 실패 평균, 차이, p.

task 마다, 스텝 수 T 층마다 따로 (gsmplus 와 gsm8k 도 합치지 않는다). 실패 50 개 미만인 층은 건너뛴다.
    차이     = 실패 평균 − 성공 평균 (원값 단위)
    p        = Welch t 검정 (두 집단 분산이 달라도 되는 평균 비교), 다중비교 보정 없음
지표 (이름은 metric_diff.py 와 같다)
    Euclid_dist (+ 합계 L), cos_dist, align, theta (스텝별 + mean_theta, sum_theta), norm, len (+ 합계), 에피소드 지표 straight_dist, tortuosity

입력  analysis/raw/<dataset>_metrics.csv   (metric_diff.py)
출력  analysis/step_table/<dataset>.md, <dataset>.csv,  step_table.tex (tectonic 으로 PDF)

Usage (레포 루트)   python test/namung/step_table.py
"""
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "analysis/raw"
OUT = ROOT / "analysis/step_table"; OUT.mkdir(parents=True, exist_ok=True)
DEC = {"Euclid_dist": 1, "cos_dist": 4, "align": 4, "theta": 4, "norm": 1, "len": 1, "episode": 4}


def cmp(s, f):
    s, f = s.dropna(), f.dropna()
    return dict(mean_s=s.mean(), mean_f=f.mean(), diff=f.mean() - s.mean(),
                p=stats.ttest_ind(f, s, equal_var=False).pvalue)


def pstr(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def layout(T):
    """[(지표, [(행 이름 ko, 행 이름 en, 열)])]"""
    tr = lambda v: [(f"스텝 {k - 1}→{k}", f"step {k - 1}$\\to${k}", f"{v}_{k}") for k in range(2, T + 1)]
    return [
        ("Euclid_dist", [("L (합계)", "L (total)", "L")] + tr("Euclid_dist")),
        ("cos_dist", tr("cos_dist")),
        ("align", tr("align")),
        ("theta", [(f"스텝 {k} 에서 꺾임", f"bend at step {k}", f"theta_{k}") for k in range(2, T)]
                  + ([("mean_theta (스텝 평균)", "mean\\_theta (mean over steps)", "mean_theta"),
                      ("sum_theta (스텝 합계)", "sum\\_theta (sum over steps)", "sum_theta")] if T > 3 else [])),
        ("norm", [(f"‖v_{k}‖", f"$\\lVert v_{{{k}}}\\rVert$", f"norm_{k}") for k in range(1, T + 1)]),
        ("len", [("Σ_{k=2..T} |s_k|", "$\\sum_{k=2}^{T} |s_k|$", "len_sum")]
                + [(f"|s_{k}|", f"$|s_{{{k}}}|$", f"len_{k}") for k in range(2, T + 1)]),
        ("episode", [("‖v_T − v_1‖", "$\\lVert v_T - v_1\\rVert$", "straight_dist"),
                     ("L / ‖v_T − v_1‖", "$L \\,/\\, \\lVert v_T - v_1\\rVert$", "tortuosity")]),
    ]


tex = ["\\documentclass[10pt]{article}", "\\usepackage[margin=2cm]{geometry}", "\\usepackage{booktabs,float,amsmath}", "\\begin{document}",
       "\\noindent diff $=$ failure mean $-$ success mean (raw units). "
       "$p$: Welch $t$-test, uncorrected. Strata with fewer than 50 failures are omitted. "
       "Transition metrics are indexed by the transition (step $k{-}1\\to k$); $v_k$ is the hidden-state vector at the last token of step $k$; $s_k$ is the token sequence of step $k$ and $|s_k|$ its number of tokens.\n"]
for ds in ("plan", "decompose", "gsmplus", "gsm8k"):
    e = pd.read_csv(RAW / f"{ds}_metrics.csv")
    md, rows = [f"# {ds}\n"], []
    tex.append(f"\\clearpage\\section*{{{ds}}}")
    for T, g in e.groupby("T"):
        g = g.copy(); g["len_sum"] = g[[f"len_{k}" for k in range(2, T + 1)]].sum(axis=1)
        s, f = g[g["status"] == 1], g[g["status"] == 0]
        if len(f) < 50:
            print(f"[{ds} T={T}] 건너뜀: 성공 {len(s)}, 실패 {len(f)}"); continue
        md.append(f"\n## {ds}, T = {T} (성공 {len(s):,}개, 실패 {len(f):,}개)\n")
        tex += [f"\\subsection*{{{ds}, $T={T}$ (success $n={len(s)}$, failure $n={len(f)}$)}}",
                "\\begin{table}[H]\\centering\\small", "\\begin{tabular}{llrrrr}", "\\toprule",
                "metric & & success & failure & diff & $p$ \\\\", "\\midrule"]
        for i, (m, items) in enumerate(layout(T)):
            dec = DEC[m]
            if m == "len":
                md.append("\n---")
            md += ["\n**‖v_k‖ (v_k = 스텝 k 마지막 토큰의 hidden 벡터, ‖·‖ = 벡터 크기)**\n" if m == "norm" else "\n**|s_k| (s_k = 스텝 k 의 토큰열, |s_k| = 그 토큰 수)**\n" if m == "len" else f"\n**{m}**\n" if m != "episode" else "",
                   "| | 성공 평균 | 실패 평균 | 차이 | p |", "|---|---|---|---|---|"]
            for j, (ko, en, col) in enumerate(items):
                c = cmp(s[col], f[col]); rows.append(dict(dataset=ds, T=T, metric=m, row=col, n_s=len(s), n_f=len(f), **c))
                dd = 1 if col in ("L", "len_sum", "straight_dist") else dec
                md.append(f"| {ko.replace('|', chr(92) + '|')} | {c['mean_s']:.{dd}f} | {c['mean_f']:.{dd}f} | {c['diff']:+.{dd + (dd == 1)}f} | {pstr(c['p'])} |")
                tex.append((("$|s_k|$" if m == "len" else "$\\lVert v_k\\rVert$" if m == "norm" else "" if m == "episode" else "\\texttt{" + m.replace("_", "\\_") + "}") if j == 0 else "") + f" & {en} & ${c['mean_s']:.{dd}f}$ & ${c['mean_f']:.{dd}f}$ "
                           f"& ${c['diff']:+.{dd + (dd == 1)}f}$ & {pstr(c['p']).replace('<', '$<$')} \\\\")
            if i < 6:
                tex.append("\\midrule" if m == "norm" else "\\addlinespace")
        tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT / f"{ds}.md").write_text("\n".join(md) + "\n")
    pd.DataFrame(rows).to_csv(OUT / f"{ds}.csv", index=False)
    print("\n".join(md))
(OUT / "step_table.tex").write_text("\n".join(tex) + "\n\\end{document}\n")
