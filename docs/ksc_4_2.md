# 4.2 초안 (2026-10-24) — success rate 그림 + 전이 거리 표

숫자 출처: predict/figures/success_rate_decompose_gsmplus.{png,csv} (그림, predict/plot.py --last-run … --combine …), metric/output/transition_table/{decompose,gsmplus}.csv (표).
run: predict/output/{decompose_status_notitle_last_token, gsmplus_status_last_token} (status probe, 스텝 마지막 토큰, shared split, class_weight=balanced, test 원 비율, seed 5개).
거리는 latent/pct_vectors 의 q=100 벡터로 캐시의 모든 에피소드에서 계산 (Decompose 성공 2,892 / 실패 15,185, GSM-Plus 7,045 / 807).

---

### 4.2 결과 정보는 step 종단에서 누적되고, failure 는 step 사이에서 덜 움직인다

**success rate.** 그림 2 는 step k 의 마지막 token 하나로 "이 episode 가 성공하는가" 를 맞히는 status probe 의 출력 P(success) 를 test episode 의 success / failure 로 나누어 step 별로 평균한 것이다 (오차막대 95% CI, 5 seed 의 test 합집합). probe 는 step 마다 따로 학습하되 모든 step 이 같은 train/test 분할을 쓰므로 한 episode 의 값을 step 을 따라 이을 수 있다. 두 선의 간격이 그 step 종단에 결과 정보가 얼마나 읽히는가이고, failure 선이 꺾이는 step 이 failure 가 드러나는 시점이다.

두 task 모두 success 선은 평평하거나 조금 오르고 failure 선은 내려간다. Decompose 에서 success 는 0.37 에서 Step 4 의 0.47 까지 오르고, failure 는 0.29 에서 Step 2 의 0.21 로 떨어진 뒤 0.17–0.18 에 머물러 간격이 0.07 에서 0.30 으로 벌어진다. GSM-Plus 에서 success 는 0.87–0.89 로 일정하고 failure 는 Step 3 까지 0.73–0.75 를 유지하다가 Step 4 에서 0.66 으로 떨어지고 Step 6 에서 0.61 에 이르러 간격이 0.12 에서 0.28 로 벌어진다. 즉 결과 정보는 어느 한 step 에 몰려 있지 않고 step 종단마다 갱신되며 누적된다. Decompose 는 Step 1→2 에서, GSM-Plus 는 Step 3→4 에서 failure 가 가장 크게 내려가는데, 이는 (i) Decompose 의 Step 2 가 mission 을 sub-goal 로 쪼개는 첫 step 이고 (ii) GSM-Plus 의 Step 4 가 평균 step 수(4.5) 부근이라 많은 episode 가 답에 가까워지는 자리라는 점과 맞는다. 선의 절대 높이는 task 의 success 비율을 따른다. Decompose 는 success 가 16% 라 success 선도 0.5 아래에 있으므로 0.5 를 기준으로 읽을 수 없고 두 선의 간격으로 읽어야 한다. GSM-Plus 는 success 가 90% 라 failure 선도 0.5 위에 있다.

**step 사이 거리.** failure 가 step 종단에서 점점 드러난다면, failure trajectory 가 step 사이에서 success 와 다르게 움직이는가를 본다. 인접 step 종단 token 의 cosine similarity 와 Euclidean distance 를 episode 마다 재서 transition 별로 success 와 failure 를 비교했다 (표 5). 앞서 본 segment 쌍 평균 행렬(heatmap) 로는 이 차이를 볼 수 없다. cosine 은 모든 쌍에서 0.87–0.98 에 몰려 있고 success 와 failure 의 평균 차이가 0.013 이하라 색으로 구분되지 않기 때문에, 차이는 분포 검정과 효과 크기로 보고한다.

표 5. 인접 transition 의 cosine similarity / Euclidean distance, success vs failure (Δ = failure − success, d = Cohen's d, p = Mann–Whitney U two-sided). cosine 에서 Δ > 0 은 failure 가 더 비슷, Euclidean 에서 Δ < 0 은 failure 가 더 가깝다는 뜻이다.

| task | transition | cos success | cos failure | d | p | euc success | euc failure | d | p |
|---|---|---|---|---|---|---|---|---|---|
| Decompose | Step 1→2 | 0.948 | 0.949 | +0.01 | 0.47 | 87.9 | 87.9 | 0.00 | 0.71 |
| | Step 2→3 | 0.971 | 0.972 | +0.03 | 0.003 | 64.9 | 64.3 | −0.02 | 0.04 |
| | Step 3→4 | 0.977 | 0.976 | −0.06 | 0.04 | 58.9 | 60.4 | +0.07 | 0.002 |
| | Step 4→5 | 0.959 | 0.958 | −0.06 | 0.04 | 81.3 | 83.6 | +0.08 | 8×10⁻⁴ |
| GSM-Plus | Step 1→2 | 0.908 | 0.910 | +0.05 | 0.13 | 91.6 | 89.6 | −0.11 | 0.007 |
| | Step 2→3 | 0.925 | 0.938 | **+0.25** | < 10⁻¹⁰ | 80.6 | 72.7 | **−0.28** | < 10⁻¹⁰ |
| | Step 3→4 | 0.909 | 0.921 | **+0.22** | 5×10⁻⁸ | 88.9 | 81.4 | **−0.25** | 2×10⁻¹⁰ |
| | Step 4→5 | 0.891 | 0.897 | +0.10 | 0.07 | 97.2 | 93.6 | −0.12 | 0.05 |
| | Step 5→6 | 0.869 | 0.880 | +0.21 | 0.02 | 106.4 | 101.7 | −0.19 | 0.11 |

Decompose 는 어느 transition 에서도 의미 있는 차이가 없다. |d| 는 0.08 이하이고 부호가 transition 마다 바뀌며, sample 이 커서 p 만 작다. GSM-Plus 는 Step 2→3 과 Step 3→4 에서 failure 가 success 보다 **더 가깝다** (cosine d = +0.25, +0.22; Euclidean d = −0.28, −0.25). step 수가 4 인 episode 만 따로 보아도 Step 3→4 에서 같은 방향이다 (cos d = +0.25, euc d = −0.32, p < 10⁻³). 즉 GSM-Plus 의 failure trajectory 는 success 와 다른 방향으로 벌어지는 것이 아니라 step 사이에서 덜 움직인다. 이는 그림 2 에서 failure 의 P(success) 가 Step 3→4 에서 가장 크게 내려가는 자리와 겹친다. 다만 효과 크기는 모두 small (|d| ≤ 0.3) 이라 transition 거리 하나로 failure 를 가를 수는 없다.

---

## 참고

- 그림 2 의 n 은 5 seed 의 test 합집합 episode 수 (Decompose success 1,931 / failure 10,175, GSM-Plus 4,740 / 532). 한 episode 가 여러 seed 의 test 에 들어가면 p 는 seed 평균.
- GSM-Plus 는 Step 6 까지만 본다 (뒤 step 은 episode 가 적어 분산이 크다). L 별 층화 표는 metric/output/transition_table/gsmplus.md 에 있다.
