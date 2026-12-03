#!/usr/bin/env Rscript
# Step-LMM v2, 각도를 넣은 버전 (t* drop): y, 거리, 각도를 모두 "t* 를 포함한 전이 두 개" 로 맞춘다. 성공 에피소드, 실패 에피소드를 따로 적합한다.
# step 바이너리 없음, 에피소드 random effect 없음, 전이는 random effect.
#
#     y2_z ~ 1 + Euclid_sum_z + theta_z + (1 | transition)
#     (거리만 넣은 식은 전이 하나 단위로 model_delta_v2.R 에서 적합한다. 여기서는 돌리지 않는다.)
#
#     창 (window) 두 가지.  a, b, c = 창의 세 스텝.  d(a→b) = ‖v_b − v_a‖ = raw csv 의 스텝 b 행의 Euclid_dist.
#         prev (앞쪽 창)   t*−2 → t*−1 → t*      t* 까지만 쓴다 (t* 뒤의 스텝을 쓰지 않는다).   t* 가 첫 전이 (1→2) 인 에피소드는 빠진다.
#         next (뒤쪽 창)   t*−1 → t*  → t*+1     y, 거리, 각도가 모두 t*+1 까지 쓴다.            t* 가 마지막 전이인 에피소드는 빠진다.
#     y2           = −(log P_c − log P_a)             창의 두 전이 동안 P(성공) 이 떨어진 양.  P 는 [EPS, 1] 로 자른 뒤 log (EPS = 1e-4).
#     Euclid_sum   = d(a→b) + d(b→c)                  창의 두 전이 길이의 합 (직선거리 ‖v_c − v_a‖ 는 각도와 겹쳐서 쓰지 않는다).
#     theta        = angle(v_b − v_a, v_c − v_b)      가운데 스텝 b 에서의 꺾임각 (라디안) = raw csv 의 스텝 b 행의 theta.
#     자료         t* drop 에피소드 (한 행 = 에피소드 하나).  t*, t* drop 의 정의는 model_delta_v2.R 과 같다 (전이 하나의 ΔP 로 정한다).
#     _z           = (값 − 평균) / 표준편차.  평균과 표준편차는 그 task, 그 창의 행 전체 (성공 + 실패) 로 구한다.
#     (1 | transition) = t* 가 어느 전이 (t*−1 → t*) 인가에 따른 y2 높이.
#     p 는 lmerTest 의 Satterthwaite t 검정.  task 마다, 창마다, 집단 (실패 / 성공) 마다 따로 적합.
#
# 입력  S_F_probing/raw/<모델>/<dataset>_{success, failure}.csv
# 출력  S_F_probing/statistics_analysis/Step_LMM/<모델>/step_lmm_angle.csv
#       (task, window, group, term, beta, se, df, t, p, n_rows, n_drop_all, n_transition, var_transition, var_resid, singular, cor_dist_theta, warnings)
#       n_drop_all = 그 task·집단의 t* drop 에피소드 전체 수,  cor_dist_theta = 그 적합 행에서 Euclid_sum 과 theta 의 Pearson 상관.
#
# Usage (레포 루트)   Rscript analysis/S_F_probing/statistics_analysis/Step_LMM/src/step_lmm_angle.R [모델]      (test/namung/model_delta_v2_angle.R 를 옮긴 것. 모델은 config.R)

suppressMessages(library(lme4))
source("analysis/config.R"); P <- paths(model_arg())
out <- P$step_lmm; dir.create(out, recursive = TRUE, showWarnings = FALSE)
TSEL <- c(plan = 5, decompose = 5, gsmplus = 4, gsm8k = 4); TASKS <- names(TSEL); EPS <- 1e-4
FORM <- y2_z ~ 1 + Euclid_sum_z + theta_z + (1 | transition)
zs <- function(v, ref) (v - mean(ref)) / sd(ref)

fit <- function(ds, wn, g, x, n_all) {
  x <- droplevels(x); w <- character(0)
  m <- withCallingHandlers(lmerTest::lmer(FORM, x, REML = TRUE),
                           warning = function(e) { w <<- c(w, conditionMessage(e)); invokeRestart("muffleWarning") }, message = function(e) invokeRestart("muffleMessage"))
  s <- coef(summary(m)); v <- as.data.frame(VarCorr(m)); tm <- setdiff(rownames(s), "(Intercept)")
  data.frame(task = ds, window = wn, group = g, term = tm, beta = s[tm, 1], se = s[tm, 2], df = s[tm, 3], t = s[tm, 4], p = s[tm, 5],
             n_rows = nrow(x), n_drop_all = n_all, n_transition = nlevels(x$transition), var_transition = v$vcov[v$grp == "transition"], var_resid = v$vcov[v$grp == "Residual"],
             singular = isSingular(m), cor_dist_theta = cor(x$Euclid_sum, x$theta), warnings = paste(unique(w), collapse = " | "), row.names = NULL)
}

R <- NULL
for (ds in TASKS) {
  d <- do.call(rbind, lapply(c("success", "failure"), function(g) { x <- read.csv(file.path(P$raw, paste0(ds, "_", g, ".csv"))); x$group <- g; x }))
  d <- d[d$T == TSEL[[ds]] & !is.na(d$p_success), ]; d <- d[order(d$episode, d$step), ]; rownames(d) <- NULL
  stopifnot(all(table(d$episode) == TSEL[[ds]]))                         # 에피소드마다 스텝 1..T 가 모두 있다
  sh <- function(v, k) ave(v, d$episode, FUN = function(u) if (k > 0) c(rep(NA, k), head(u, -k)) else c(tail(u, k), rep(NA, -k)))   # k > 0: k 스텝 앞의 값, k < 0: 뒤의 값
  d$P_prev <- sh(d$p_success, 1); d$dP <- d$p_success - d$P_prev
  lp <- log(pmax(d$p_success, EPS))
  # prev: a = t*−2, b = t*−1, c = t*        next: a = t*−1, b = t*, c = t*+1        (행 = 스텝 t*)
  d$y2_prev <- sh(lp, 2) - lp;            d$sum_prev <- sh(d$Euclid_dist, 1) + d$Euclid_dist;  d$th_prev <- sh(d$theta, 1)
  d$y2_next <- sh(lp, 1) - sh(lp, -1);    d$sum_next <- d$Euclid_dist + sh(d$Euclid_dist, -1); d$th_next <- d$theta
  d <- d[d$step >= 2, ]; d$transition <- factor(paste0(d$step - 1, "→", d$step))
  # 에피소드별 t* (ΔP 가 가장 작은 전이) 와 t* drop 여부
  
  ep <- do.call(rbind, lapply(split(d, d$episode), function(e) { i <- which.min(e$dP)
    data.frame(episode = e$episode[1], tstep = e$step[i], clear = e$dP[i] < 0 & e$P_prev[i] >= 0.5 & e$p_success[i] < 0.5) }))
  ca <- ep[ep$clear, ]; xa <- d[paste(d$episode, d$step) %in% paste(ca$episode, ca$tstep), ]   # task 의 t* drop 행 전체
  for (wn in c("prev", "next")) {
    x <- data.frame(group = xa$group, transition = xa$transition, y2 = xa[[paste0("y2_", wn)]], Euclid_sum = xa[[paste0("sum_", wn)]], theta = xa[[paste0("th_", wn)]])
    x <- x[complete.cases(x), ]                                            # 창의 세 스텝이 다 있는 행 (성공 + 실패)
    x$y2_z <- zs(x$y2, x$y2); x$Euclid_sum_z <- zs(x$Euclid_sum, x$Euclid_sum); x$theta_z <- zs(x$theta, x$theta)
    for (g in c("failure", "success")) {
      R <- rbind(R, fit(ds, wn, g, x[x$group == g, ], sum(xa$group == g)))
      cat(sprintf("[angle] %-10s %-4s %-8s rows %5d of %5d t* drop   transitions: %s\n", ds, wn, g, sum(x$group == g), sum(xa$group == g),
                  paste(names(table(droplevels(x$transition[x$group == g]))), table(droplevels(x$transition[x$group == g])), collapse = ", ")))
    }
  }
}
write.csv(R, file.path(out, "step_lmm_angle.csv"), row.names = FALSE)
options(width = 250); print(R[, 1:16], digits = 4)
cat("saved →", file.path(out, "step_lmm_angle.csv"), "\n")
