# 은닉 상태 분석을 통한 LLM 계획 추론 실패의 상태 형성과 상태 전이 구분

(1. 서론 — 팀원 작성)

## 2. 연구 배경

### 2.1 Chain-of-Thought 와 step state

Chain-of-Thought(CoT)는 모델이 최종 답을 내기 전에 중간 추론을 "Step 1, Step 2, …" 로 나누어 생성하게 하는 prompting 방법이다. 텍스트에서는 step 이 분명히 나뉘어 보이지만, 각 step 이 모델 내부에서도 서로 다른 state 로 표현되는지, 그리고 한 step 의 state 가 다음 step 으로 제대로 이어지는지는 텍스트만 봐서는 알 수 없다.

기존 연구들은 CoT 추론을 hidden state 공간 위의 trajectory 로 보고, step 경계 token 의 hidden state 로 그 trajectory 를 분석해 왔다[1, 2]. Sun 등[1] 은 수학 문제에서 step 마다 서로 다른 subspace 가 만들어지고 layer 가 깊어질수록 그 분리가 뚜렷해진다는 것, 그리고 correct trajectory 와 incorrect trajectory 가 후반 step 에서 갈라져 중간 step 의 hidden state 만으로 정답 여부를 AUC 최대 0.87 까지 예측할 수 있다는 것을 보였다. 다만 이 연구들은 (i) step 의 수와 내용을 모델이 스스로 정하는 수학 추론만 다뤘고, (ii) step 하나를 경계 token 하나로 대표했으며, (iii) correct 와 incorrect 가 "갈라진다" 는 것까지만 보였을 뿐, 그 갈라짐이 step state 가 제대로 만들어지지 않아서인지(state formation) state 사이를 옮겨가는 과정이 어긋나서인지(state transition) 는 구분하지 않았다.

이 세 가지 한계는 다음과 같이 보완한다. step 의 state 를 경계 token 하나가 아니라 step 에 속한 token 구간 전체로 보고, step 형식이 prompt 로 강제되는 planning task 와 형식이 자유로운 task 를 나란히 두며, state formation 은 step 끼리의 선형 구분 가능성으로, state transition 은 인접 step 의 hidden state 사이 거리로 따로 잰다. success episode 와 failure episode 사이에서 formation 은 차이가 없고 transition 만 차이가 난다면, 실패는 transition 의 문제라고 말할 수 있다.

### 2.2 BabyAI planning task 와 GSM8K

**BabyAI.** BabyAI[3] 는 MiniGrid 위에 만들어진 grid world 환경으로, agent 가 "go to the red ball" 같은 자연어 mission 을 수행한다. LLM-BabyBench[4] 는 이 환경을 텍스트로 서술해 LLM 에 주고 평가하는 benchmark 이며, 그중 Plan 과 Decompose 두 task 를 쓴다. Plan 은 방 구조와 object 의 좌표, agent 의 위치와 방향을 서술한 prompt 에서 목표까지의 action sequence(left, right, forward …) 를 내는 task 이고, 낸 sequence 를 환경에서 실행해 목표에 도달하면 success 다. Decompose 는 mission 을 subgoal 의 열로 분해하는 task 다. subgoal 은 BabyAI 의 내장 planner(bot) 가 mission 을 풀 때 쓰는 중간 목표 단위로, (GoNextToSubgoal, (x, y)) 는 좌표 (x, y) 옆까지 이동하기, (OpenSubgoal) 은 앞의 문 열기, (PickupSubgoal) 과 (DropSubgoal) 은 object 집기와 내려놓기처럼 "어디로 가서 무엇을 할지" 만 정하고 실제 left, right, forward 같은 action 으로 푸는 것은 bot 이 맡는다. 즉 Plan 이 저수준 action 을 직접 내는 task 라면 Decompose 는 그 위 단계의 계획을 내는 task 다. 평가는 bot 의 subgoal stack 을 LLM 이 낸 subgoal 로 초기화해서 실행하고, bot 이 subgoal 을 추가하지 않고 mission 을 끝내면 success 다. 두 task 모두 prompt 가 step 의 수와 제목을 지정한다. Plan 은 "Identify the mission goal", "Map out the environment layout", "Break down the mission into actions", "Plan the path", "Verify the plan" 의 다섯 step 이고, Decompose 는 목표·object·interaction 파악, 이동 전략, subgoal 변환, subgoal 정렬의 여섯 step 이다. 모델은 이 제목을 그대로 따라 쓴다.

**GSM8K.** 초등 수준 수학 문장제 dataset[5] 이다. prompt 는 [1] 의 CoT template 을 그대로 써서 "Step [n]: " 형식으로 풀고 "####" 뒤에 답을 쓰게 하며, step 의 수와 내용은 모델이 정한다. 생성된 step 수는 2 에서 12 까지 변하고 step 제목은 96% 가 서로 다르다.

두 환경의 결정적 차이는 step 형식이 강제되는 정도다. BabyAI 는 step state 의 formation 이 prompt 에 의해 밖에서 주어지는 환경이고, GSM8K 는 모델이 스스로 만들어야 하는 환경이다.

### 2.3 Linear probing

probing 은 학습된 LLM 을 변경하지 않고 hidden state 만 뽑아 둔 다음, 그 token embedding vector 를 입력으로 받아 알고 싶은 label 을 맞히는 작은 분류기를 따로 학습시키는 방법이다[6, 7]. probe 가 label 을 잘 맞히면 그 정보가 hidden state 안에 들어 있다는 뜻이고, 못 맞히면 없거나 읽어 내기 어려운 형태로 들어 있다는 뜻이다. probe 는 로지스틱 회귀와 같은 선형 분류기를 사용한다. 복잡한 신경망을 사용할 경우 정보가 LLM 안에 있던 것인지 probe 가 만든 것인지 구분이 되지 않기 때문이다[6]. 또 probe 가 무엇을 보고 맞히는지를 가리는 control 조건이 필요하다[8].

step 을 하나의 state 로 보려면 먼저 각 step 이 모델 내부에서 다른 step 과 구별되어야 한다. 이 성질을 step 의 identity 라 부르고, step k 의 hidden state 가 다른 step 의 hidden state 와 선형으로 구분되는 정도로 잰다. Sun 등[1] 은 step 경계 token 하나의 hidden state 에 probe 를 걸어 그 step 이 몇 번째인지와 최종 답이 맞을지를 예측했다. 같은 두 종류의 probe 를 쓰되, 입력을 경계 token 하나가 아니라 한 step 내부의 여러 상대 위치, 즉 step 길이의 5%, 10%, 30%, 50%, 70%, 90%, 95%, 100% 지점에서 뽑은 token 의 hidden state 로 넓혀 정보가 step 의 어느 지점에서 읽히는지를 본다. step identity probe 는 hidden state 가 어느 step 의 것인지를 맞히는 분류기로, step 의 identity 가 얼마나 만들어졌는지를 재는 데 쓴다. success/failure probe 는 hidden state 를 보고 그 에피소드가 결국 성공할지를 맞히는 분류기로, step 마다 따로 학습해 결과 정보가 어느 step 에서 쌓이고 어느 step 에서 사라지는지를 보는 데 쓴다.

## 3. 연구 방법

### 3.1 실험 환경

**모델과 생성.** 모든 trajectory 는 Qwen3-32B[9] 로 생성했다. thinking mode 는 끄고 vLLM 에서 greedy decoding(temperature 0) 을 썼으며, BabyAI 는 최대 32,768 token, GSM8K 는 [1] 과 같이 최대 512 token 으로 제한했다. Plan 과 Decompose 는 level 당 seed 20,000개, GSM8K 는 train 과 test 전체를 생성했다.

**hidden state 추출.** 생성된 텍스트를 생성 때와 같은 chat template 으로 다시 렌더링해 모델에 한 번 통과시키고, 마지막 layer 의 hidden state(d = 5120) 를 token 마다 bf16 으로 저장했다. 출력 텍스트는 정규식으로 "Step N" 헤더를 찾아 [prompt][Step 1]…[Step N][answer] segment 로 나눴다. answer segment 는 Plan 에서 "The LLM's action sequence is:", Decompose 에서 `<START>`, GSM8K 에서 "####" 가 시작하는 줄부터다. step 을 구분하는 "Step N" marker token 은 입력에서 제거해서 marker 자체가 분석에 들어가지 않게 했고, step 제목까지 지운 변형(notitle) 을 따로 만들어 제목 어휘의 영향을 가리는 데 썼다. Decompose 의 Step 6 "Sequence the subgoals" 는 본문이 중앙값 1줄이고 15% 는 제목뿐이라 사실상 answer 의 머리말이므로, answer segment 에 합쳐 step segment 는 1–5 가 되게 했다. prompt 가 지정한 step 수와 다른 trajectory(Plan 5, Decompose 6 이 아닌 경우), marker 를 뗀 뒤 10 token 미만인 step 이 있는 trajectory, GSM8K 에서 step 수가 6 을 넘는 trajectory 는 제외했다. success 는 Plan 은 CR, Decompose 는 PR, GSM8K 는 정답 일치로 뒀다. 표 1 은 최종 episode 수다. task 하나의 hidden state 가 약 600 GB 다.

표 1. task 별 episode 수

| task | success | failure | step 수 |
|---|---|---|---|
| BabyAI Plan | 5,249 | 14,332 | 5 (고정) |
| BabyAI Decompose | 2,968 | 15,620 | 5 (고정, Step 6 은 answer 에 병합) |
| GSM8K (train + test) | 7,784 | 278 | 2–6 (가변) |

**평가 위치.** 길이 n 인 segment 의 q% 위치는 t = ⌈qn/100⌉ 번째 token(0-based 위치 t − 1) 으로 정의한다. q = 100 은 segment 마지막 token 이고, 짧은 segment 에서 여러 q 가 같은 token 을 가리키면 그대로 둔다. 입력은 그 위치 token 의 hidden state vector 하나다.

**probe.** 모든 linear probe 는 train set 의 평균·표준편차로 표준화한 뒤 L2 regularization(C = 1) 을 건 logistic regression 을 class-balanced weight 로 학습한 것이다. split 은 episode 단위 8:2 로 해서 같은 episode 의 token 이 train 과 test 에 섞이지 않게 했고, success/failure probe 에서는 success 비율을 stratify 했다. seed 5개(42, 123, 456, 789, 1011) 의 평균과 표준편차를 보고한다. probe 는 모든 q 위치의 sample 을 섞어 하나로 학습하고, 평가는 q 마다 따로 한다. 행 수가 수십만 개(Plan success·failure 전체, q 8개: 약 94만 행 × 5120) 라 같은 objective 를 GPU 에서 L-BFGS 로 풀었다.

### 3.2 실험 설계

**(A) State formation — step identity probe.** step k 마다 probe 를 하나씩 둔다. 모든 episode 의 모든 segment 에서 뽑은 hidden state h 가 학습 데이터이고, label 은 h 가 step k 의 segment 에서 왔으면 positive, 다른 step 이나 answer segment 에서 왔으면 negative 다. step 의 identity 가 성패와 관련 있는지 보기 위해 success episode 만으로, failure episode 만으로 각각 학습·평가해서 두 AUC 를 비교한다. 구분이 step 의 내용에서 오는지 반복되는 형식에서 오는지 가리기 위해 두 control 을 둔다. Control 1 은 입력을 segment 의 첫 번째 token 하나로 제한한 것이고, Control 2 는 step 제목까지 지운 notitle 입력이다. 또 q 를 1–10% 와 90–100% 에서 1% 간격으로 촘촘히 둔 실행으로 segment 의 어느 위치에서 구분이 가장 약한지 본다. GSM8K 는 전체 episode 로 학습·평가한다.

**(B) 결과 정보의 누적 — success/failure probe.** 역시 step k 마다 probe 를 하나씩 두지만, 학습 데이터는 step k 의 segment 에서 뽑은 h 로만 제한한다. label 은 h 가 속한 episode 가 success 면 positive, failure 면 negative 다. positive 와 negative 가 같은 step 에서 오므로 probe 는 step 번호가 아니라 그 step 의 hidden state 에 담긴 결과 정보만 본다. Plan, Decompose, GSM8K 각각에서 step 축의 AUC 변화 Δ(k) = AUC(k) − AUC(k − 1) 을 보고, Plan 은 notitle 입력으로도 돌려 제목의 영향을 가린다. 같은 probe 와 같은 split 에서 test set 을 success episode 만, failure episode 만으로 나눠 threshold 0.5 의 class 별 recall 을 잰다. 전체 AUC 가 떨어지는 step 에서 두 recall 이 같이 떨어지면 정보가 없는 step 이고, 한쪽만 떨어지면 그 class 가 가려지는 step 이다.

**(C) State transition — segment 간 거리.** 인접한 두 segment 의 마지막 token(q = 100) hidden state a, b 사이의 cosine distance 1 − a·b/(|a||b|) 를 transition Step k→k+1 의 거리로 정의한다. transition 마다 success·failure episode 의 평균과 95% CI, 차이의 Cohen's d, Mann–Whitney U test 의 p 값을 구한다. 인접 transition 뿐 아니라 모든 segment 쌍의 평균 거리 행렬을 success, failure, failure − success 세 장으로 그린다. Plan 전체 episode(success 5,249 / failure 14,332) 를 쓴다.

## 4. 결과

### 4.1 State formation 은 강제되며 success 와 failure 를 가르지 않는다

표 2 는 Plan 의 step identity probe AUC 다. success episode 와 failure episode 모두 모든 step 에서 0.98 이상이고, 두 집단의 차이는 모든 step 과 q 에서 0.002 이하다. step 제목을 지워도 0.96 이상이고, segment 의 첫 token 하나만으로도 0.998 이상이다. Decompose 도 같았다. 즉 BabyAI 에서 step state 는 segment 가 시작되자마자 완전히 구분되는데, 이는 prompt 가 지정한 step 형식을 모델이 그대로 따라 쓰기 때문이다. 이 환경에서 state formation 은 success 와 failure 에 아무 정보도 주지 않는다.

표 2. Plan step identity probe AUC (q 평균)

| 입력 | Step 1 | Step 2 | Step 3 | Step 4 | Step 5 | answer |
|---|---|---|---|---|---|---|
| success episode | 1.000 | 0.998 | 0.988 | 0.984 | 0.995 | 1.000 |
| failure episode | 1.000 | 0.998 | 0.988 | 0.982 | 0.995 | 1.000 |
| notitle, success | 1.000 | 0.995 | 0.977 | 0.961 | 0.990 | 1.000 |
| notitle, failure | 1.000 | 0.995 | 0.979 | 0.963 | 0.989 | 1.000 |
| 첫 token 1개 | 1.000 | 1.000 | 0.999 | 0.998 | 0.999 | 1.000 |

반면 step 형식이 자유로운 GSM8K 에서는 Step 1 과 answer segment 만 1.0 이고, Step 2 부터 Step 6 은 q = 50% 에서 0.82–0.92, q = 100% 에서 0.93–0.98 이다(표 3). 모델이 step 을 스스로 만들어야 하는 환경에서는 step state 가 자명하게 구분되지 않는다.

표 3. GSM8K step identity probe AUC

| q | Step 1 | Step 2 | Step 3 | Step 4 | Step 5 | Step 6 | answer |
|---|---|---|---|---|---|---|---|
| 5% | 1.000 | 0.965 | 0.864 | 0.904 | 0.942 | 0.944 | 1.000 |
| 50% | 0.995 | 0.909 | 0.823 | 0.884 | 0.916 | 0.924 | 1.000 |
| 100% | 1.000 | 0.983 | 0.933 | 0.941 | 0.965 | 0.979 | 1.000 |

### 4.2 결과 정보는 step 이 진행될수록 쌓이고 특정 step 에서 사라진다

표 4 는 step 별 success/failure probe AUC 다. 세 task 모두 step 이 진행될수록 AUC 가 올라가 answer segment 에서 0.72–0.77 에 이른다. notitle 과의 차이는 0.01 이하라, 이 신호는 step 제목이나 어휘가 아니라 step 의 내용에서 온다. segment 안에서는 마지막 token(q = 100) 의 AUC 가 거의 항상 가장 높아서, 결과 정보는 step 을 끝맺는 token 에 모인다.

표 4. step 별 success/failure probe AUC (q 평균)

| task | Step 1 | Step 2 | Step 3 | Step 4 | Step 5 | Step 6 | answer |
|---|---|---|---|---|---|---|---|
| Plan | 0.662 | 0.587 | 0.651 | 0.670 | 0.674 | – | 0.741 |
| Plan, notitle | 0.674 | 0.595 | 0.659 | 0.674 | 0.677 | – | 0.744 |
| Decompose | 0.592 | 0.634 | 0.680 | 0.772 | 0.753 | – | 0.735 |
| GSM8K | 0.550 | 0.588 | 0.593 | 0.620 | 0.653 | 0.715 | 0.725 |

Plan 에서는 Step 2 에서 AUC 가 0.66 에서 0.59 로 떨어졌다가(Δ(2) = −0.08) Step 3 에서 회복한다. Step 2 는 환경의 사실(grid 크기, 위치, object) 을 옮겨 적는 "Map out the environment layout" step 이다. 같은 probe 의 test set 을 class 별로 나누면(표 5) failure episode 의 recall 이 success episode 보다 모든 step 에서 높고, 격차는 Step 2 와 Step 3 에서 0.09–0.13 으로 가장 크다. Step 2 에서 success recall 은 0.52 로 chance 수준이다. 따라서 Step 2 는 failure 가 결정되는 step 이 아니라 결과에 대한 정보가 없는 step 이고, answer segment 에 가면 두 recall 이 0.66 과 0.69 로 다시 모인다. Decompose 는 Step 4 까지 단조 증가해 0.77 에 이르고, GSM8K 는 Step 6 까지 단조 증가한다. 다만 GSM8K 는 success 가 96% 인 imbalanced data 이고 후반 step 으로 갈수록 failure episode 가 줄어(Step 6 에서 37개) 후반 값의 분산이 크다.

표 5. Plan success/failure probe 의 class 별 accuracy (threshold 0.5, q 평균)

| | Step 1 | Step 2 | Step 3 | Step 4 | Step 5 | answer |
|---|---|---|---|---|---|---|
| 전체 | 0.638 | 0.586 | 0.643 | 0.643 | 0.646 | 0.682 |
| success episode | 0.582 | 0.519 | 0.550 | 0.584 | 0.590 | 0.656 |
| failure episode | 0.658 | 0.610 | 0.676 | 0.665 | 0.667 | 0.692 |

### 4.3 failure trajectory 는 특정 transition 에서 인접 step 간 거리가 크다

표 6 은 Plan 의 인접 transition cosine distance 에서 failure 와 success 의 차이다. Step 3→4 transition 에서 failure episode 의 거리가 유의하게 크고(d = 0.19, p < 10⁻⁴³), Step 2→3 에서는 반대로 success episode 가 더 멀다(d = −0.15). Step 3 은 mission 을 action 으로 분해하는 step, Step 4 는 분해한 action 을 실제 경로로 옮기는 step 으로, failure trajectory 는 바로 이 transition 에서 success trajectory 와 다른 방향으로 움직인다. 인접하지 않은 쌍까지 포함한 segment 쌍 거리 행렬(그림 1) 에서도 failure − success 차이는 Step 4, Step 5, answer 행에서 양수이고, Step 1–3 사이에서는 0 에 가깝거나 음수다. 즉 failure trajectory 는 Step 3 까지는 success trajectory 와 비슷하게 가다가 Step 4 부터 떨어져 나간다.

표 6. Plan 인접 transition 의 cosine distance, failure − success (d > 0 이면 failure 가 더 멂, success 5,249 / failure 14,332)

| transition | success 평균 | failure 평균 | Cohen's d | p (Mann–Whitney) |
|---|---|---|---|---|
| prompt→Step 1 | 0.0916 | 0.0906 | −0.065 | 5×10⁻⁷ |
| Step 1→2 | 0.0613 | 0.0602 | −0.034 | 0.07 |
| Step 2→3 | 0.0414 | 0.0362 | −0.154 | 3×10⁻²⁷ |
| Step 3→4 | 0.0765 | 0.0858 | **+0.194** | 2×10⁻⁴⁴ |
| Step 4→5 | 0.0425 | 0.0455 | +0.064 | 6×10⁻⁶ |
| Step 5→answer | 1.117 | 1.130 | +0.102 | 6×10⁻¹² |

effect size 는 모두 small(|d| ≤ 0.2) 이고, sample 이 커서 p 값은 작지만 transition 거리 하나로 failure 를 예측할 수는 없다. Decompose 에서는 인접 transition 의 success·failure 차이가 거의 없었다.

### 4.4 종합

BabyAI Plan 에서 step state 의 formation 은 success 와 failure 에 차이가 없고(4.1), 결과 정보는 step 이 진행되며 쌓이되 Step 2 에서 비는 구간이 있으며(4.2), failure trajectory 는 Step 3→4 transition 에서 success trajectory 와 갈라진다(4.3). 형식이 강제된 planning 에서 실패는 state formation 이 아니라 state transition 에서 드러난다.

## 5. 결론

본 연구는 CoT planning 이 실패할 때 문제가 step state 의 formation 에 있는지 state 사이의 transition 에 있는지를 hidden state 로 구분했다. step 형식이 prompt 로 강제되는 BabyAI 에서는 step state 가 segment 의 첫 token 부터 완전히 만들어지며, 이는 success 와 failure 를 전혀 가르지 않았다. 반면 결과에 대한 정보는 step 이 진행될수록 hidden state 에 쌓여 step 의 마지막 token 에 집중됐고, failure trajectory 는 action 분해에서 경로 계획으로 넘어가는 transition 에서 success trajectory 보다 유의하게 먼 거리를 보였다. 즉 형식이 강제된 planning 의 실패는 state formation 이 아닌 state transition 의 문제로 나타난다. step 형식이 자유로운 GSM8K 에서는 step state 가 자명하게 만들어지지 않아, formation 자체가 success 와 failure 에 관여할 가능성이 열려 있다.

본 연구는 마지막 layer 와 linear probe 만 봤고 transition 거리의 effect size 가 작다는 한계가 있다. 앞으로 episode 마다 결과 정보가 급락하는 지점을 찾아 그 지점의 transition 거리를 검정하고, GSM8K 에서 success 와 failure episode 별 state formation 을 비교하며, 중간 layer 로 분석을 넓힐 계획이다.

## 참고문헌

[1] L. Sun, H. Dong, B. Qiao, Q. Lin, D. Zhang, and S. Rajmohan, "LLM Reasoning as Trajectories: Step-Specific Representation Geometry and Correctness Signals," Proc. ACL 2026 (Long Papers), pp. 26872–26887, 2026. arXiv:2604.05655.
[2] H. Damirchi et al., "Truth as a Trajectory: What Internal Representations Reveal About Large Language Model Reasoning," Proc. ACL 2026 (Long Papers), 2026.
[3] M. Chevalier-Boisvert et al., "BabyAI: A Platform to Study the Sample Efficiency of Grounded Language Learning," Proc. ICLR 2019.
[4] O. Choukrani, I. Malek, D. Orel, et al., "LLM-BabyBench: Understanding and Evaluating Grounded Planning and Reasoning in LLMs," arXiv:2505.12135, 2025.
[5] K. Cobbe et al., "Training Verifiers to Solve Math Word Problems," arXiv:2110.14168, 2021.
[6] G. Alain and Y. Bengio, "Understanding Intermediate Layers Using Linear Classifier Probes," arXiv:1610.01644, 2016.
[7] Y. Belinkov, "Probing Classifiers: Promises, Shortcomings, and Advances," Computational Linguistics, vol. 48, no. 1, pp. 207–219, 2022.
[8] J. Hewitt and P. Liang, "Designing and Interpreting Probes with Control Tasks," Proc. EMNLP 2019.
[9] Qwen Team, "Qwen3 Technical Report," arXiv:2505.09388, 2025.

---

그림 후보 (본문 삽입용)
- 그림 1: `metric/output/pct_dist/plan/.../p5-10-30-50-70-90-95-100_prompt/inter_matrix.png` (segment 쌍 cosine distance 행렬, success/failure/Δ)
- 그림 2: `predict/output/by_q/status_by_task.png` (step×q success/failure probe AUC, 세 task)
- 그림 3: `predict/output/plan_status_pct/by_q_class.png` (class 별 accuracy)
