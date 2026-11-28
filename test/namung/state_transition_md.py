#!/usr/bin/env python
"""State Transition 개요의 각 항목을 model_delta.R (Episode-Logit) 과 probe t* 자료로 채운 md 를 만든다. 새 계산은 하지 않는다.
step 바이너리가 들어간 Step-LMM, t* drop 회귀는 삭제했다 (2026-11-23). 실험1 과 (2-3) 의 통계 모델 자리는 새 식이 정해지면 채운다.

입력  analysis/model_delta/episode_logit_coef.csv,  analysis/probe_table/<ds>_tstar.csv,  analysis/tstar_align/{<ds>_within, metrics_within}.csv
출력  analysis/state_transition.md

Usage (레포 루트)   python test/namung/state_transition_md.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
AN = ROOT / "analysis"
TASKS = ["plan", "decompose", "gsmplus", "gsm8k"]
ps = lambda p: "–" if pd.isna(p) else "<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"
star = lambda p: " \\*\\*\\*" if p < 0.001 else " \\*\\*" if p < 0.01 else " \\*" if p < 0.05 else ""
B = pd.read_csv(AN / "model_delta" / "episode_logit_coef.csv")


def bcoef(term, dec):
    out = [f"**결과: `{term}` 의 계수 β (se)**\n", "| task | T | 성공 | 실패 | β (se) | z | p |", "|---|---|---|---|---|---|---|"]
    for ds in TASKS:
        r = B[(B.task == ds) & (B.term == term)].iloc[0]
        out.append(f"| {ds} | {5 if ds in ('plan', 'decompose') else 4} | {int(r.n_success):,} | {int(r.n_fail):,} | {r.beta:+.{dec}f} ({r.se:.{dec}f}){star(r.p)} | {r.z:+.2f} | {ps(r.p)} |")
    return out + [""]


o = ["# State Transition — 지금 있는 자료로 채운 것\n",
     "표기: v_k = 스텝 k 마지막 토큰의 마지막 층 hidden 벡터, T = 그 에피소드의 스텝 수, P_k = status probe 가 스텝 k 의 v_k 로 낸 P(성공). 괄호 안은 표준오차 (se). 그림은 `analysis/` 아래 경로.\n",
     "통계 모델은 **task 마다 따로**, **task 마다 스텝 수 T 하나만** 써서 적합했다: plan, decompose 는 T = 5 (전부 5), gsmplus, gsm8k 는 T = 4.",
     "별표는 모델이 낸 그 계수의 p (양측): \\* p < 0.05, \\*\\* p < 0.01, \\*\\*\\* p < 0.001.\n",
     "| 항목 | 상태 | 쓴 자료 |", "|---|---|---|",
     "| 실험1: one-step 전이 거리 | 식을 다시 정하는 중 | 없음 (step 바이너리가 들어간 Step-LMM 은 삭제) |",
     "| 실험1 한계: 실패 위치가 에피소드마다 다름 | 자료 있음 | probe t* 분포 |",
     "| (2-1) 전체 길이 | 함 | Episode-Logit (task 별 로지스틱 회귀) |",
     "| (2-2) tortuosity | 함 | Episode-Logit (task 별 로지스틱 회귀) |",
     "| (2-3) 프로빙으로 찾은 실패 위치의 전이 거리 | 일부 | t* 정렬 (KSC 방식). t* drop 회귀는 식을 다시 정하는 중 (step 바이너리가 들어간 식은 삭제) |",
     "| 한계: 같은 에피소드의 성공·실패 궤적 비교 | 안 함 | 없음 |\n",
     "---\n", "## 실험1: one-step 전이 거리와 그 전이에서의 P(성공) 변화\n",
     "**식**\n", "```\nEuclid_dist_k = ‖v_k − v_{k−1}‖                          (전이 k−1 → k, k = 2 … T)\ny_k           = −(log P_k − log P_{k−1})                (그 전이에서 P(성공) 이 떨어지면 y > 0)\n```\n",
     "- 통계 모델은 식을 다시 정하는 중이다. step 바이너리 (`stepA→B`) 가 들어간 Step-LMM 은 삭제했다.\n"]
o += [
      "---\n", "## 실험1 한계: 실패한 위치는 에피소드마다 다르다\n",
      "**식**\n", "```\nP_k = status probe 가 스텝 k 의 v_k 로 낸 P(성공)\nt*  = argmin_k (P_k − P_{k−1})          에피소드 안에서 P(성공) 이 가장 크게 떨어진 스텝\n```\n",
      "**어떻게 계산했나**\n",
      "- status probe: 스텝마다 하나씩 학습한 선형 로지스틱 probe. v_k 로 그 에피소드의 성공 여부를 맞힌다 (`predict/probing.py --label status`).",
      "- probe 값이 있는 test 에피소드의 실패 에피소드마다 t* 를 구하고, 같은 t* 끼리 개수를 셌다. t* 의 정의는 KSC 의 `metric/pointwise/distance_test.py` 그대로.\n",
      "**그림**  [model_delta/tstar_dist.png] (모델에 쓴 네 층: plan T = 5, decompose T = 5, gsmplus T = 4, gsm8k T = 4 의 막대그래프), [probe_table/tstar_dist.png] (모든 층)\n",
      "**결과: 실패 에피소드의 t* 분포**\n", "| task | T | t* = 2 | 3 | 4 | 5 | 6 | 없음 | 실패 수 |", "|---|---|---|---|---|---|---|---|---|"]
for ds in TASKS:
    t = pd.read_csv(AN / f"probe_table/{ds}_tstar.csv")
    for T, g in t.groupby("T"):
        if g.n_f.sum() < 50:
            continue
        g = g.set_index(g.tstar.astype(str))
        cell = lambda k: f"{int(g.at[k, 'n_f']):,} ({g.at[k, 'share_f']:.1%})" if k in g.index and g.at[k, "n_f"] > 0 else ("–" if k != "none" else "0")
        o.append(f"| {ds} | {T} | " + " | ".join(cell(str(k)) for k in (2, 3, 4, 5, 6)) + f" | {cell('none')} | {int(g.n_f.sum()):,} |")
o += ["", "- 한 층 안에서 t* 가 여러 스텝에 나뉘어 있다.\n"]

o += [
      "---\n", "## 실험2\n", "### (2-1) 전체 길이\n",
      "**식**\n", "```\nL = Σ_{k=2..T} ‖v_k − v_{k−1}‖                          (에피소드 하나에 값 하나)\n\nEpisode-Logit (로지스틱 회귀):  success ~ L + tortuosity + mean_theta          task 마다 따로\n```\n",
      "**어떻게 계산했나**\n",
      "- 에피소드 하나가 한 행이다. y = `success` (성공 1 / 실패 0). β > 0 이면 그 값이 클수록 성공 쪽.",
      "- `L`, `tortuosity`, `mean_theta` 를 한 식에 같이 넣었다. 각 β 는 나머지 두 요인이 같을 때의 값.",
      "- task 마다 방향이 반대인 계수가 많아 네 task 를 합치지 않았다. random effect 없는 로지스틱 회귀 (R `glm`, p 는 Wald z 검정).\n",
      "**그림**  [model_delta/episode_logit.png]\n"]
o += bcoef("L", 4)
o += ["### (2-2) tortuosity\n", "**식**\n",
      "```\ntortuosity = L / ‖v_T − v_1‖               (직선거리 대비 실제로 움직인 거리의 배수. 1 이면 직선)\nmean_theta = 평균_{k=2..T−1} theta_k        (theta_k = 스텝 k 에서 들어온 방향과 나가는 방향 사이의 각, 라디안)\n```\n",
      "**어떻게 계산했나**\n", "- (2-1) 과 같은 Episode-Logit 의 계수다.\n", "**그림**  [model_delta/episode_logit.png]\n"]
o += bcoef("tortuosity", 3) + bcoef("mean_theta", 3)
o += ["### (2-3) 프로빙으로 찾은 실패 위치에서의 전이 거리\n", "(개요에는 (2-2) 로 두 번 적혀 있다.)\n", "**식**\n",
      "```\nt* = argmin_k (P_k − P_{k−1})                              (P(성공) 이 가장 크게 떨어진 스텝)\n```\n",
      "**어떻게 계산했나**\n",
      "- 통계 모델 (t* drop 회귀) 은 식을 다시 정하는 중이다. step 바이너리 (`stepA→B`) 가 들어간 식은 삭제했다.",
      "- 아래는 t* 한 지점만 골라 같은 에피소드의 다른 위치와 비교한 KSC 방식의 값이다.\n"]
o += ["**같은 에피소드 안에서의 비교 (KSC 방식, 통계 모델 아님)**\n",
      "```\ne = (t* 위치의 값) − (같은 에피소드의 나머지 위치 값의 평균)\n```\n",
      "- 에피소드마다 e 를 구해 평균·중앙값을 내고 e 에 Wilcoxon signed-rank (양측) 을 했다. e > 0 이면 실패 위치의 값이 같은 에피소드의 다른 위치보다 크다.",
      "- 아래 첫 표는 KSC 와 같이 gsm 을 스텝 수 구분 없이 합친 값이다.\n",
      "**결과: `Euclid_dist`, `cos_dist` 의 e**\n", "| task | 집단 | n | 거리 | e 평균 | e 중앙값 | e > 0 비율 | p (Wilcoxon) |", "|---|---|---|---|---|---|---|---|"]
for ds in TASKS:
    for _, r in pd.read_csv(AN / f"tstar_align/{ds}_within.csv").iterrows():
        g = "실패 (실제 t*)" if r.group == "failure" else "성공 (가짜 t*)"
        o.append(f"| {ds} | {g} | {int(r.n):,} | Euclid_dist | {r.Euclid_e_mean:+.2f} | {r.Euclid_e_median:+.2f} | {r.Euclid_frac_pos:.1%} | {ps(r.Euclid_p)} |")
        o.append(f"| {ds} | {g} | {int(r.n):,} | cos_dist | {r.cos_e_mean:+.4f} | {r.cos_e_median:+.4f} | {r.cos_frac_pos:.1%} | {ps(r.cos_p)} |")
o += ["", "**결과: 다른 지표의 e** (task × T 별; t* 위치 = `cos_dist`·`align` 은 t* 로 들어온 전이, `theta`·`norm`·`len` 은 스텝 t*)\n",
      "그림  [tstar_align/metrics_curve.png] (τ = 위치 − t* 별 평균; 파랑 = 실패, 빨강 = 성공 가짜 t*)\n",
      "| task | T | 지표 | 실패: n | e 평균 | e 중앙값 | e > 0 | p | 성공 (가짜 t*): n | e 평균 | e 중앙값 | e > 0 | p |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
W = pd.read_csv(AN / "tstar_align/metrics_within.csv"); DEC = {"cos_dist": 4, "align": 3, "theta": 3, "norm": 2, "len": 2}
for (ds, N, m), g in W.groupby(["dataset", "N", "metric"], sort=False):
    c = [ds, str(N), f"`{m}`"]
    for st in ("failure", "success"):
        r = g[g.group == st].iloc[0]; d = DEC[m]
        c += [f"{int(r.n_e):,}"] + (["–"] * 4 if r.n_e == 0 else [f"{r.e_mean:+.{d}f}", f"{r.e_median:+.{d}f}", f"{r.frac_pos:.1%}", ps(r.p)])
    o.append("| " + " | ".join(c) + " |")
o += ["", "---\n", "## 위 실험들의 한계: 같은 에피소드의 성공 궤적과 실패 궤적 비교\n",
      "- **하지 않았다.** 지금 자료는 같은 task 안의 서로 다른 에피소드 (서로 다른 문제) 를 성공 집단과 실패 집단으로 나눠 비교한 것이다.",
      "- 같은 문제에 대해 성공 궤적과 실패 궤적을 둘 다 만든 자료 (temperature 등으로 여러 번 생성) 는 지금 분석에 쓴 자료에 없다.",
      "- 이 비교를 하려면 생성 단계부터 새로 돌려야 한다.\n",
      "---\n", "## 파일\n",
      "| 내용 | 결과 | 코드 |", "|---|---|---|",

      "| Episode-Logit | `model_delta/episode_logit_coef.csv`, `model_delta.md` | `test/namung/model_delta.R`, `model_delta_plot.py` |",
      "| t* 분포 | `probe_table/<task>_tstar.csv`, `tstar_dist.png` | `test/namung/probe_table.py`, `tstar_dist_plot.py` |",
      "| t* 정렬 (KSC 방식) | `tstar_align/<task>_within.csv`, `metrics_within.csv` | `test/namung/tstar_align.py`, `tstar_align_metrics.py` |"]
(AN / "state_transition.md").write_text("\n".join(o) + "\n")
print("saved →", AN / "state_transition.md", len(o), "lines")
