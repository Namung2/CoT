#!/usr/bin/env python
"""analysis/state_formation.md 를 만든다: State formation 통계 모델 (y = −log P(step)) 의 식, 계산 방법, 결과 표.

입력  analysis/model_formation/{formation_coef, formation_step, formation_var, formation_desc, formation_dist}.csv
출력  analysis/state_formation.md

Usage (레포 루트)   python test/namung/state_formation_md.py
"""
from pathlib import Path

import pandas as pd

A = Path(__file__).resolve().parents[2] / "analysis"; D = A / "model_formation"
TASKS = ["plan", "decompose", "gsmplus", "gsm8k"]; TT = {"plan": 5, "decompose": 5, "gsmplus": 4, "gsm8k": 4}; KG = {"failure": "실패", "success": "성공"}
QS = [5, 10, 30, 50, 70, 90, 95, 100]
ps = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"
st = lambda p: " \\*\\*\\*" if p < 0.001 else " \\*\\*" if p < 0.01 else " \\*" if p < 0.05 else ""
C = pd.read_csv(D / "formation_coef.csv").set_index("task"); S = pd.read_csv(D / "formation_step.csv"); V = pd.read_csv(D / "formation_var.csv").set_index("task")
M = pd.read_csv(D / "formation_desc.csv"); Q = pd.read_csv(D / "formation_dist.csv").set_index(["task", "group"])

o = ["# State Formation — step probe 의 P(step) 으로 본 통계 모델", "",
     "표기: h = 마지막 층 hidden 벡터, T = 그 에피소드의 스텝 수, P(step) = step probe 의 자기 step 분류기가 그 지점에 낸 확률. 괄호 안은 표준오차 (se). 그림은 `analysis/` 아래 경로.", "",
     "통계 모델은 **task 마다 따로**, **task 마다 스텝 수 T 하나만** 써서 적합했다: plan, decompose 는 T = 5, gsmplus, gsm8k 는 T = 4.",
     "별표는 모델이 낸 그 계수의 p (양측): \\* p < 0.05, \\*\\* p < 0.01, \\*\\*\\* p < 0.001.", "",
     "State transition 쪽 (`state_transition.md`) 은 status probe 의 P(success) 를 쓴다. 여기서 쓰는 P(step) 은 다른 probe (step probe) 의 값이다.", "",
     "| | probe | 묻는 것 | y |", "|---|---|---|---|",
     "| Formation (이 문서) | step probe | 이 지점이 몇 번째 step 인가 | −log P(step) |",
     "| Transition | status probe | 이 에피소드가 성공하는가 | −(log P(success)_k − log P(success)_{k−1}) |", "", "---", "",
     "## 실패 에피소드에서 step 이 덜 형성되는가", "", "**식**", "", "```",
     "h_{e,k,q}       = 에피소드 e, step k, step 안 q% 지점 토큰의 마지막 층 hidden 벡터      (q = 5, 10, 30, 50, 70, 90, 95, 100)",
     "P(step)_{e,k,q} = σ( w_k · h_{e,k,q} + b_k )                                   (step k 분류기가 그 지점에 낸 확률)",
     "y_{e,k,q}       = −log P(step)_{e,k,q}                                        (자기 step 으로 덜 읽힐수록 y 가 크다)", "",
     "공통:    BabyAI (T = 5)  y ~ 0 + step1 + step2 + step3 + step4 + step5 + pos10 + pos30 + pos50 + pos70 + pos90 + pos95 + pos100 + failure + (1 | episode)",
     "         GSM    (T = 4)  y ~ 0 + step1 + step2 + step3 + step4 + pos10 + pos30 + pos50 + pos70 + pos90 + pos95 + pos100 + failure + (1 | episode)", "",
     "step별:  BabyAI (T = 5)  y ~ 0 + step1 + … + step5 + pos10 + … + pos100 + step1:failure + step2:failure + step3:failure + step4:failure + step5:failure + (1 | episode)",
     "         GSM    (T = 4)  y ~ 0 + step1 + … + step4 + pos10 + … + pos100 + step1:failure + step2:failure + step3:failure + step4:failure + (1 | episode)",
     "```", "", "**어떻게 계산했나**", "",
     "- 한 행 = 에피소드 × step × 위치. step 마다 8개 위치를 모두 쓴다.",
     "- step probe: step 수만큼 분류기가 있는 one-vs-rest 선형 로지스틱 probe. step k 분류기는 그 지점이 step k 이면 1, 다른 step 이면 0 을 맞히도록 학습했다 (`predict/probing.py --label step`).",
     "- 각 분류기는 모든 step 의 지점에 확률을 낸다. 그중 **자기 step 의 분류기가 낸 값만** 쓴다 (step 2 의 지점에는 step 2 분류기의 확률).",
     "- y = −log P(step). P(step) = 1 이면 y = 0, P(step) = 0.5 이면 y = 0.69. P 에 0 이 있어 [0.0001, 1] 로 자른 뒤 log 를 씌웠다 (y 의 최댓값 9.21).",
     "- 한 에피소드가 여러 seed 의 test 에 들어 있으면 P(step) 을 seed 평균으로 썼다 (probe 는 seed 5개).",
     "- `stepK` = 그 행이 step K 이면 1, 아니면 0. `0 +` 로 절편을 빼서 모든 step 이 들어간다. `posQ` = 그 행이 Q% 지점이면 1 (5% 가 기준이라 `pos5` 항이 없다). 둘 다 통제 항이고 계수는 보고하지 않는다.",
     "- `failure` = 실패 에피소드 1, 성공 에피소드 0. **계수 > 0 이면 실패 에피소드에서 y 가 더 크다** (자기 step 으로 덜 읽힌다).",
     "- `stepK:failure` 의 계수 = step K 에서 실패와 성공의 y 차이.",
     "- `(1 | episode)` 는 에피소드마다의 기본 높이.",
     "- 성공·실패 에피소드를 한 모델에 같이 넣었다. `failure` 의 계수가 두 집단의 차이에 대한 검정이다.",
     "- probe 값이 있는 test 에피소드 (R `lmerTest`, p 는 Satterthwaite t 검정).",
     "- `step 간 차이의 p` = 공통 모델과 step별 모델의 우도비 검정 (failure 의 효과가 step 마다 다른가).", "",
     "**그림**  [model_formation/formation_failure.png] (`failure` 의 계수), [model_formation/formation_y_mean.png] (step × 위치별 y 평균), [model_formation/formation_y_dist.png] (y 의 분포)", "",
     "**결과: `failure` 의 계수 (공통)**", "", "| task | T | 성공 | 실패 | 행 수 | `failure` β (se) | t | p |", "|---|---|---|---|---|---|---|---|"]
for ds in TASKS:
    r = C.loc[ds]; o.append(f"| {ds} | {TT[ds]} | {int(r.n_success):,} | {int(r.n_failure):,} | {int(r.n_rows):,} | {r.beta:+.4f} ({r.se:.4f}){st(r.p)} | {r.t:+.2f} | {ps(r.p)} |")
o += ["", "**결과: `stepK:failure` 의 계수 (se) (step별)**", "", "| task | step 1 | step 2 | step 3 | step 4 | step 5 | step 간 차이의 p |", "|---|---|---|---|---|---|---|"]
for ds in TASKS:
    r = S[S.task == ds].set_index("step")
    o.append(f"| {ds} | " + " | ".join(f"{r.loc[k].beta:+.4f} ({r.loc[k].se:.4f}){st(r.loc[k].p)}" if k in r.index else "–" for k in range(1, 6)) + f" | {ps(r.p_interaction.iloc[0])} |")
o += ["", "**분산 성분 (공통)**", "", "| task | episode | 잔차 | singular |", "|---|---|---|---|"]
for ds in TASKS:
    r = V.loc[ds]; o.append(f"| {ds} | {r.var_episode:.4f} | {r.var_resid:.4f} | {'예' if r.singular else '아니오'} |")
o += ["", "**원값 요약: y 의 분포** (step 과 위치를 합친 값)", "",
      "| task | 집단 | 행 수 | P(step) ≥ 0.99 | P(step) < 0.5 | 잘린 행 | y 평균 (sd) | 중앙값 | 75% | 95% | 99% |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for ds in TASKS:
    for g in ("failure", "success"):
        r = Q.loc[(ds, g)]
        o.append(f"| {ds} | {KG[g]} | {int(r.rows):,} | {r.pct_p_ge_099:.1f}% | {r.pct_p_lt_05:.1f}% | {r.pct_clipped:.2f}% | {r['mean']:.3f} ({r.sd:.3f}) | {r['median']:.3f} | {r.q75:.3f} | {r.q95:.3f} | {r.q99:.3f} |")
o += ["", "**원값 요약: step × 위치별 y 평균**", "", "| task | step | 집단 | " + " | ".join(f"{q}%" for q in QS) + " |", "|---|---|---|" + "---|" * len(QS)]
for ds in TASKS:
    t = M[M.task == ds]
    for k in sorted(t.step.unique()):
        for g in ("failure", "success"):
            r = t[(t.step == k) & (t.group == g)].set_index("q").loc[QS]; o.append(f"| {ds} | {k} | {KG[g]} | " + " | ".join(f"{v:.4f}" for v in r.y_mean) + " |")
o += ["", "---", "", "## 읽을 때 주의", "",
      "- y 가 0 에 몰려 있고 오른쪽으로 치우쳐 있다 (위 분포 표). 선형 혼합 모델의 잔차 정규 가정과 거리가 있다.",
      "- 위치 효과 (`posQ`) 를 모든 step 에 하나로 두었다. step × 위치별 평균 표에서는 위치에 따른 모양이 step 마다 다르다.",
      "- formation 그림의 AUC 와 같은 값이 아니다. AUC 는 그 step 이 다른 step 과 구분되는 정도를 집단 전체에 값 하나로 내고, y 는 자기 step 분류기의 확률 하나를 지점마다 본다.",
      "- P(step) 의 seed 평균, [0.0001, 1] 자르기, 위치 8개를 모두 쓰는 것은 다른 선택도 가능한 부분이다.", "",
      "---", "", "## 파일", "", "| 내용 | 결과 | 코드 |", "|---|---|---|",
      "| y = −log P(step) | `model_formation/formation_y.csv.gz`, `formation_desc.csv`, `formation_dist.csv` | `test/namung/model_formation_prep.py` |",
      "| 통계 모델 | `model_formation/formation_coef.csv`, `formation_step.csv`, `formation_var.csv` | `test/namung/model_formation.R` |",
      "| 그림 | `model_formation/formation_failure.png`, `formation_y_mean.png`, `formation_y_dist.png` | `test/namung/model_formation_plot.py` |",
      "| 이 문서 | `state_formation.md` | `test/namung/state_formation_md.py` |"]
(A / "state_formation.md").write_text("\n".join(o) + "\n")
print("saved →", A / "state_formation.md")
