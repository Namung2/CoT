#!/usr/bin/env python
"""metric_diff.py 의 raw 평균 표를 LaTeX 로 옮긴다 (값은 그대로, 검정 없음).

입력  analysis/metric_diff/<dataset>.csv
출력  analysis/tex/metric_<dataset>.tex   task 하나의 표들 (\\input 용, booktabs 필요)
      analysis/tex/metric_all.tex         네 task 를 모은 단독 문서 (pdflatex 로 바로 컴파일)
표    T 층마다 두 개: (1) 스텝 지표 — 행 = 지표 × (success, failure, diff), 열 = 스텝
                      (2) 에피소드 지표 — success mean (sd), failure mean (sd), diff
      diff = failure − success.

Usage (레포 루트)   python test/namung/metric_tex.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "analysis/metric_diff"
OUT = ROOT / "analysis/tex"; OUT.mkdir(parents=True, exist_ok=True)
STEP = ["Euclid_dist", "cos_dist", "align", "theta", "norm", "len"]
EPI = ["L", "straight_dist", "tortuosity", "mean_theta", "sum_theta"]
DEC = {"Euclid_dist": 1, "cos_dist": 4, "align": 4, "theta": 4, "norm": 1, "len": 1,
       "L": 1, "straight_dist": 1, "tortuosity": 4, "mean_theta": 4, "sum_theta": 4}


def tt(s):
    return "\\texttt{" + s.replace("_", "\\_") + "}"


def num(v, m, sign=False):
    d = DEC[m] + (1 if sign and DEC[m] == 1 else 0)          # 차이는 한 자리 더
    return f"${v:+.{d}f}$" if sign else f"${v:.{d}f}$"


def tables(ds):
    c = pd.read_csv(SRC / f"{ds}.csv", dtype={"step": str})
    out = []
    for T, g in c.groupby("T"):
        ns, nf = int(g["n_s"].max()), int(g["n_f"].max())
        s = g[g["step"] != "episode"].copy(); s["step"] = s["step"].astype(int)
        lines = ["\\begin{table}[H]\\centering\\small",
                 f"\\caption{{{ds}, $T={T}$: step-level raw means. success $n={ns}$, failure $n={nf}$; "
                 "diff $=$ failure $-$ success.}",
                 "\\begin{tabular}{ll" + "r" * T + "}", "\\toprule",
                 "metric & & " + " & ".join(f"step {k}" for k in range(1, T + 1)) + " \\\\", "\\midrule"]
        for i, m in enumerate(STEP):
            r = s[s["metric"] == m].set_index("step")
            for j, (lab, col, sg) in enumerate((("success", "mean_s", False), ("failure", "mean_f", False), ("diff", "diff", True))):
                cells = [num(r.loc[k, col], m, sg) if k in r.index else "--" for k in range(1, T + 1)]
                lines.append((tt(m) if j == 0 else "") + f" & {lab} & " + " & ".join(cells) + " \\\\")
            if i < len(STEP) - 1:
                lines.append("\\addlinespace")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
        e = g[g["step"] == "episode"].set_index("metric")
        lines += ["\\begin{table}[H]\\centering\\small",
                  f"\\caption{{{ds}, $T={T}$: episode-level raw means (sd).}}",
                  "\\begin{tabular}{lrrr}", "\\toprule", "metric & success & failure & diff \\\\", "\\midrule"]
        for m in EPI:
            if m in e.index:
                r = e.loc[m]
                lines.append(f"{tt(m)} & {num(r['mean_s'], m)} ({num(r['sd_s'], m)}) & {num(r['mean_f'], m)} ({num(r['sd_f'], m)}) "
                             f"& {num(r['diff'], m, True)} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
        out += lines
    return "\n".join(out)


DEFS = r"""\section*{Definitions}
$v_k$: hidden-state vector at the last token of step $k$ ($k = 1..T$). No transformation or standardisation.

\medskip\noindent
\begin{tabular}{ll}
\toprule
\texttt{Euclid\_dist}$_k$ & $\lVert v_k - v_{k-1}\rVert$ (transition into step $k$), $k=2..T$ \\
\texttt{cos\_dist}$_k$ & $1-\cos(v_{k-1}, v_k)$, $k=2..T$ \\
\texttt{align}$_k$ & $\cos(v_k - v_{k-1},\, v_T - v_1)$, $k=2..T$ \\
\texttt{theta}$_k$ & angle (rad) between transitions $k{-}1\!\to\!k$ and $k\!\to\!k{+}1$, $k=2..T-1$ \\
\texttt{norm}$_k$ & $\lVert v_k\rVert$, $k=1..T$ \\
\texttt{len}$_k$ & number of tokens in step $k$ (text length, not a hidden-state quantity), $k=2..T$ \\
\texttt{L} & $\sum_k \texttt{Euclid\_dist}_k$ \\
\texttt{straight\_dist} & $\lVert v_T - v_1\rVert$ \\
\texttt{tortuosity} & \texttt{L} / \texttt{straight\_dist} \\
\texttt{mean\_theta}, \texttt{sum\_theta} & mean and sum of \texttt{theta}$_k$ \\
\bottomrule
\end{tabular}
"""

parts = []
for ds in ("plan", "decompose", "gsmplus", "gsm8k"):
    t = tables(ds)
    (OUT / f"metric_{ds}.tex").write_text(t)
    parts.append(f"\\section*{{{ds}}}\n" + t)
(OUT / "metric_all.tex").write_text(
    "\\documentclass[10pt]{article}\n\\usepackage[margin=2cm]{geometry}\n\\usepackage{booktabs,float,amsmath}\n\\begin{document}\n"
    + DEFS + "\n" + "\n\\clearpage\n".join(parts) + "\\end{document}\n")
print("saved →", OUT)
