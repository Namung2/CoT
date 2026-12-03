#!/usr/bin/env python
"""status probe 표 두 가지.  step_table.py 와 같은 형식 (성공 평균, 실패 평균, 차이, p).

(1) success rate — 스텝 k 의 P(success) 평균을 성공 / 실패 test 에피소드로 나눈 것.
        predict/plot.py 의 success_rate.csv (p_mean) 와 같은 양이다. 여기서는 스텝 수 T 층으로 더 나눈다.
(2) 실패 지점 t* — 에피소드마다 P(success) 가 가장 크게 떨어진 스텝.
        metric/pointwise/distance_test.py 의 정의 그대로:  t* = argmin_k (P_k − P_{k−1}),  k = 2..T.  떨어지는 스텝이 없으면 그 에피소드는 제외.
        실패 에피소드의 t* 분포와, 비교용으로 성공 에피소드에 같은 계산을 한 분포를 나란히 적는다.
        P_{t*−1} → P_{t*} = 그 지점 직전과 그 지점의 P 평균.

P(success) = status probe (predict/probing.py --label status, 스텝 k 마지막 토큰 벡터 → 에피소드 성공 여부) 가 낸 확률.
    probe run: plan/decompose = *_status_notitle_last_token, gsmplus/gsm8k = *_status_last_token
    test 에피소드에만 값이 있다 (seed 5 개 중 test 에 들어간 seed 들의 평균). 그래서 에피소드 수가 step_table 보다 적다.
차이 = 실패 평균 − 성공 평균.  p = Welch t 검정, 다중비교 보정 없음.
task 마다, 스텝 수 T 층마다 따로. 실패 50 개 미만인 층은 건너뛴다.

입력  S_F_probing/raw/<모델>/<dataset>_{success,failure}.csv   (raw_tables.py)
출력  S_F_probing/statistics_analysis/tstar_drop/<모델>/probe_table/<dataset>.md, <dataset>.csv (success rate), <dataset>_tstar.csv (실패 지점), probe_table.tex (tectonic 으로 PDF)

Usage (레포 루트)   python analysis/S_F_probing/statistics_analysis/tstar_drop/src/probe_table.py [모델]      (test/namung/probe_table.py 를 옮긴 것. 경로는 config.py)
"""
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / "config.py").exists())))      # analysis/ (config.py)
from config import PRED, ROOT, paths_from_argv  # noqa: E402
CFG = paths_from_argv()

RAW = CFG["raw"]
OUT = CFG["tstar"] / "probe_table"; OUT.mkdir(parents=True, exist_ok=True)


def pstr(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def tstar(g):
    """에피소드 × 스텝 P 표 → (t* 시리즈, 직전 P, 그 지점 P). 떨어지는 스텝이 없는 에피소드는 뺀다."""
    w = g.pivot(index="episode", columns="step", values="p_success")
    D = w.diff(axis=1).iloc[:, 1:]
    t, drop = D.idxmin(axis=1), D.min(axis=1)
    t = t[drop < 0].astype(int)
    prev = pd.Series([w.at[e, k - 1] for e, k in t.items()], index=t.index)
    at = pd.Series([w.at[e, k] for e, k in t.items()], index=t.index)
    return len(w), t, prev, at


tex = ["\\documentclass[10pt]{article}", "\\usepackage[margin=2cm]{geometry}", "\\usepackage{booktabs,float,amsmath}", "\\begin{document}",
       "\\noindent $P_k$: probability of success given by the status probe from $v_k$ (hidden-state vector at the last token of step $k$). "
       "One linear probe per step, trained on train episodes (success and failure mixed); values are from held-out test episodes only. "
       "\\textbf{Success rate} $=$ mean of $P_k$ over success / failure episodes. diff $=$ failure mean $-$ success mean. $p$: Welch $t$-test, uncorrected. "
       "\\textbf{Failure point} $t^* = \\arg\\min_k (P_k - P_{k-1})$, $k = 2..T$: the step with the largest drop of $P$ within an episode "
       "(episodes with no drop are excluded). The same quantity computed on success episodes is given for comparison. "
       "Strata with fewer than 50 failures are omitted.\n"]
for ds in ("plan", "decompose", "gsmplus", "gsm8k"):
    s, f = pd.read_csv(RAW / f"{ds}_success.csv"), pd.read_csv(RAW / f"{ds}_failure.csv")
    md, rows, trows = [f"# {ds} — status probe  (run: {PRED[ds]})\n"], [], []
    tex.append(f"\\clearpage\\section*{{{ds}}}")
    for T in sorted(s["T"].unique()):
        a, b = s[s["T"] == T], f[f["T"] == T]
        ns, nf = a["episode"].nunique(), b["episode"].nunique()
        if nf < 50:
            print(f"[{ds} T={T}] 건너뜀: 성공 {ns}, 실패 {nf}"); continue
        # (1) success rate
        md += [f"\n## {ds}, T = {T} (test 에피소드: 성공 {ns:,}개, 실패 {nf:,}개)\n", "**success rate (P(success) 평균)**\n",
               "| | 성공 평균 | 실패 평균 | 차이 | p |", "|---|---|---|---|---|"]
        tex += [f"\\subsection*{{{ds}, $T={T}$ (test episodes: success $n={ns}$, failure $n={nf}$)}}",
                "\\begin{table}[H]\\centering\\small", "\\begin{tabular}{lrrrr}", "\\toprule",
                "success rate & success & failure & diff & $p$ \\\\", "\\midrule"]
        for k in range(1, T + 1):
            x, y = a.loc[a["step"] == k, "p_success"], b.loc[b["step"] == k, "p_success"]
            d, p = y.mean() - x.mean(), stats.ttest_ind(y, x, equal_var=False).pvalue
            rows.append(dict(dataset=ds, T=T, step=k, n_s=len(x), n_f=len(y), mean_s=x.mean(), mean_f=y.mean(), diff=d, p=p))
            md.append(f"| P_{k} (스텝 {k}) | {x.mean():.4f} | {y.mean():.4f} | {d:+.4f} | {pstr(p)} |")
            tex.append(f"$P_{{{k}}}$ & ${x.mean():.4f}$ & ${y.mean():.4f}$ & ${d:+.4f}$ & {pstr(p).replace('<', '$<$')} \\\\")
        tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        # (2) 실패 지점 t*
        (n_f, tf, pf, af), (n_s, ts, ps, as_) = tstar(b), tstar(a)
        md += ["\n**실패 지점 t\\* = P 가 가장 크게 떨어진 스텝 (에피소드마다)**\n",
               "| t\\* | 실패 에피소드 수 | 실패 비율 | 실패: 직전 P → 그 지점 P | 성공 에피소드 수 | 성공 비율 | 성공: 직전 P → 그 지점 P |", "|---|---|---|---|---|---|---|"]
        tex += ["\\begin{table}[H]\\centering\\small", "\\begin{tabular}{lrrcrrc}", "\\toprule",
                " & \\multicolumn{3}{c}{failure episodes} & \\multicolumn{3}{c}{success episodes} \\\\",
                "$t^*$ & $n$ & share & $P_{t^*-1}\\to P_{t^*}$ & $n$ & share & $P_{t^*-1}\\to P_{t^*}$ \\\\", "\\midrule"]
        for k in range(2, T + 1):
            mf, ms = tf == k, ts == k
            trows.append(dict(dataset=ds, T=T, tstar=k, n_f=int(mf.sum()), share_f=mf.sum() / n_f, P_prev_f=pf[mf].mean(), P_at_f=af[mf].mean(),
                              n_s=int(ms.sum()), share_s=ms.sum() / n_s, P_prev_s=ps[ms].mean(), P_at_s=as_[ms].mean()))
            md.append(f"| 스텝 {k} | {mf.sum():,} | {mf.sum() / n_f:.1%} | {pf[mf].mean():.3f} → {af[mf].mean():.3f} "
                      f"| {ms.sum():,} | {ms.sum() / n_s:.1%} | {ps[ms].mean():.3f} → {as_[ms].mean():.3f} |")
            tex.append(f"step {k} & ${mf.sum()}$ & ${100 * mf.sum() / n_f:.1f}\\%$ & ${pf[mf].mean():.3f}\\to{af[mf].mean():.3f}$ "
                       f"& ${ms.sum()}$ & ${100 * ms.sum() / n_s:.1f}\\%$ & ${ps[ms].mean():.3f}\\to{as_[ms].mean():.3f}$ \\\\")
        nd_f, nd_s = n_f - len(tf), n_s - len(ts)
        trows.append(dict(dataset=ds, T=T, tstar="none", n_f=nd_f, share_f=nd_f / n_f, n_s=nd_s, share_s=nd_s / n_s))
        md.append(f"| 떨어진 스텝 없음 | {nd_f:,} | {nd_f / n_f:.1%} | – | {nd_s:,} | {nd_s / n_s:.1%} | – |")
        md.append(f"| 전체 | {n_f:,} | 100% | {pf.mean():.3f} → {af.mean():.3f} | {n_s:,} | 100% | {ps.mean():.3f} → {as_.mean():.3f} |")
        tex += [f"no drop & ${nd_f}$ & ${100 * nd_f / n_f:.1f}\\%$ & -- & ${nd_s}$ & ${100 * nd_s / n_s:.1f}\\%$ & -- \\\\", "\\midrule",
                f"all & ${n_f}$ & & ${pf.mean():.3f}\\to{af.mean():.3f}$ & ${n_s}$ & & ${ps.mean():.3f}\\to{as_.mean():.3f}$ \\\\",
                "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT / f"{ds}.md").write_text("\n".join(md) + "\n")
    pd.DataFrame(rows).to_csv(OUT / f"{ds}.csv", index=False)
    pd.DataFrame(trows).to_csv(OUT / f"{ds}_tstar.csv", index=False)
    print("\n".join(md))
(OUT / "probe_table.tex").write_text("\n".join(tex) + "\n\\end{document}\n")
