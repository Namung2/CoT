# 협업규칙

## 변경사항

1. 코드 push 생기면 다음과 같이 change.md 작성

> change: 26.10.08 -누가-
> 파일 이름, line num(n ~ n , n ~ n ), call name(함수명):
> 로직:

2. 디코에 push했다고 말까지 하기

코드 짜는거 확인을 해야함

- 어디까지 말로 아니며 매주 월요일 5시에 랩실에 있으면 모여서 change.md 에있는거 ~아이디어까지 설명 코드가 완성이 되야함( 파일럿 단위 200 )
- 화요일날 부터 GPU 쓰면 될듯
- 절대금지: 혼자서 데이터를 돌리면 안댐 optimal 방법론을 정하는 방식이니까(교수님 의견) -> test 할때 20% 정도만 해놓고 이거도 test/ 아래 두는게  제일 좋은데.. scripts/*
- 주말엔 그냥 20% 돌리고 문제 없다 하면 change 작성하고 ~~~ 각자 파일럿이 생기면 out/namung, out/이름 -> 요론느낌으로 저장하고 logs/도 마찬가지
- 시각화 까지 하고싶으면 visual/
- 진짜 중요한거 커밋 메시지 fix: , feat: , delete: 3가지만 지켜서  push 하기
- 몰래 돌리고싶다면 안바꾸고  git add . 안하고 스테이징환경에서만 하기 ~~~ commit 금지 ~~~
- 목표: 서로 무슨 코드를 구상하는지 확인하고 다음 단계로 넘어가기( 방법이 바뀐다면 교수님탓 )
- Docs/ ~

출력 디렉토리만 바꿔서~~~~이름씩

코드 변경사항 아니더라도 실행 run 뭐 실행했는지 어떤 경우 있는지 여기에 써도 좋을듯

# 코드 수정

## 26.10.12 -철진-

extract.py, 코드 전체 수정(추상화)했구요.

그리고 이제 extract.py에서 또 다음 로직 추가했어요.

- decompsoe는 마지막 스텝이 사실상 터미널이랑 문맥이 일치해서(Step 6: header뒤에 바로 터미널) 그냥 마지막 스텝부터 터미널로 취급하도록 했구요
- 근데 위 로직은 원래 총 스텝이 6일때만 유효한데(Step이 6인 경우가 98% 이상, Step이 5가 마지막 스텝인 경우에는 Step 5랑 터미널이랑 확실히 구분됨) 애매해서 그냥 Step 6인 경우만 보고 나머지는 제외하기로 한 것임
- 그리고 Step N 제거 했을 때 토큰 수가 10개 미만인 친구들은 그냥 버리기로 한 것임

main.py랑 spectral.py에서 extract.py 참조해서 쓰는데, 일단 extract.py만 수정해서 나머지 두 코드도 고쳐야한다는 것임~

그리고 이거 pro6000에서 전역으로 되어있던 깃허브 계정 설정, 원래 sunwoolee로 그냥 박혀있었는데 이거 뻇다헤
나는 tmux session cot에서 dolzin window만들고, 이 터미널에서만 내 깃허브계정 로그인해서 쓰는중인 것임!!

## 26.10.13 -철진-

extract.py, line 173-199,`ddef _marker_spans`def _marker_spans

main.py, 스크립트 전체 삭제

원래는 "\nStep N: {header}\n"에서 Step N만 빼서 forwward pass했는데 이제는 그냥 이 라인 전체를 지우고 forard pass합니다.
이렇게한 이유는 프로빙 했을 때 스텝의 초반토큰에서부터 프로빙 AUC 1.0 찍혀가지고 그래요.

음 물론 정확한건 아니고 추측이지만, 스텝마다 고유한 헤더가 존재하는데(프롬프트에서 알려준 헤더를 똑같이 따라함), 이 헤더를 보고 스텝을 맞추는 게 아닌가 싶긴해요.

헤더까지 뺀 경우에도 스텝 초반 토큰부터 정확도가 높다면, 그냥 나중에 논문 쓸 때 ablation study로 헤더도 뺐봤는데 의미 없다~ 이렇게 말할 지표가 생기는 것이고,
정확도가 낮다면 헤더가 초반에 그 스텝을 구분하는데, 큰 영향을 준다(뭐 당연한 말)~ 이런식으로 말할 수 있을 것 같아요~

+ (16:28) 아직 push 는  안했고 코드 좀 보고 push 하겠습니다.
+ main.py는 12일에 코드 바꾸면서 수정할 곳이 너무 많아서 그냥 다시 짤려고 삭제했구요. 지금은 extract.py에서 extact_run으로 실행시키면 됩니다~

## 26.10.13 -선우-

metric/pct_cache.py, metric/pct_distance.py 생성

용도 : step별 % 위치 임베딩 간 거리 분석 (`"LLM Reasoning as Trajectories" 논문의 전체 step 버전 + step 안 % 간 거리`)

실행(전체돌림, 캐시 decompose + plan)

결과 :

- 성공/오답 차이는 n 이 커서 † 는 붙지만 효과 크기 d ≤ 0.2 로 작음. decompose 는 사실상 차이 없음.
- plan Step 3→4 에서 오답이 거리가 더 멂 (d 0.22)
- plan answer 초반 % 쌍에서 성공이 더 멂 (d −0.3~−0.5)

## 26.10.14 -남웅-

## 26.11.02 -선우-

ksc쓸때 만든 것들 정리
metric/transition_bar.py, probe_proj.py, tsne.py, cos_euc.py 데이터셋별로 png+csv 저장하고 figures/ 밑에 _all은 png만 저장하게 정리.
metric/divergence.py - 검정(MWU, Wilcoxon)코드 output에 결과만 출력하게 정리하고 그림은 transition_bar.py에서 그리게 둠.

새로 만든것
metric/delta_v_pca.py  생성

뭐하는거냐면 :

준비

1. 모든 에피소드의 스텝 마지막 벡터 v1, v2, v3, ...를 읽는다
2. 모든 쌍의 ∆v(v_j - v_i)를 계산한다
3. 성공 에피소드의 ∆v 쌍 전부를 PCA fit한다. -> PC1, PC2 두 축을 얻어 고정한다.

묶음마다 반복

4. 묶음으로 나눠서 찍기(∆v 쌍들을 전부 점으로 PCA에 찍으면 보기 어려움)

- (a) 인접한 쌍들만 : 1->2, 2->3, 3->4, 4->5
- (b) step1 기준 누적 : 1->2, 1->3, 1->4, 1->5 (2 기준 누적, 3 기준 누적 도 따로따로 봐야함)

5. 성공 전체의 ∆v 중 a, b 해당 묶음에 속하는 것만 PC 축에 투영해 알파 0.05(투명하게) 정도의 회색 점으로 찍는다.
6. 실패 에피소드를 하나 골라서 그 에피소드의 같은 묶음 ∆v를 같은 축에 투영해 빨강 점으로 찍고, 순서대로 선으로 잇고 1->2 처럼 라벨링
7. 성공 에피소드도 전체 중에서 하나 골라서 전체 성공 찍혀있는 PC 축 위에 진한 파랑 점으로 찍고 순서대로 선으로 잇고 라벨링
   해서 성공 에피소드/ 실패 에피소드를 전부(지금은 한 10장씩만) 찍어서 비교
   -> 결과물 : a(성공/실패)*10개, b(성공/실패)*10개

그렇게 해서 결과적으로 보는것

- 각 실패 에피소드에서 빨간 점이 회색 띠 밖으로 나가는 전이가 있는지, 나간 뒤 돌아오는지를 보기 + 성공 에피소드들과도 비교해서 성공도 그정도 튀는지 보기

## 26.11.09 -선우-

metric/ 재구성함

ksc 쓸때 만든 것들 -> metric/pointwise 에 전부 정리 (distance : 유클리디안, 코사인 거리/ distance_bar : figure 생성, distance_test : mwu, cliff 검증)
ksc 이후 실험 새 방향 -> metric/transition에 정리 

common.py <- pointwise, transition 둘다에 필요한 공통 함수 정리

pct_cache 는 inference 안으로 옮김 마지막 캐시 뽑는거 output이 latent에 저장되니까 inference에 넣는게 나을거같음

gsbs 삭제함

## 26.11.11 -선우-

inference/extract.py, Qwen3-8B 궤적도 뽑을 수 있게 모델을 인자로 뺌 (추출 방식은 그대로, 마지막 층)

- extract_run(..., model=MODEL) 추가. 궤적 행의 "model" 과 다르면 에러 (토큰 열이 안 맞으니까). 청크 헤더 "model" 에 기록.
- 셸 진입점 추가: `python inference/extract.py --task gsm8k --level gsm8k-test --mode test --data-dir ... --out-root ... --model Qwen/Qwen3-8B`
- 8B 결과는 generation/trajectory/qwen3-8b/, latent/hidden_states_qwen3-8b/, latent/pct_vectors_qwen3-8b/ 로 32B 와 분리
- 8B 로 세 개 다 생성해 봤는데 성공률이 32B 와 거의 같아서 (gsm8k test 93.2% vs 94.5%, gsmplus 83.7% vs 86.3%) 궤적 삭제함. extract.py 의 model 인자는 남겨 둠.
