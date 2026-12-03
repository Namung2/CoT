#!/usr/bin/env Rscript
# Step-LMM v2 (t* drop): t* drop 전이에서 거리와 P(성공) 변화의 관계. 성공 에피소드, 실패 에피소드를 따로 적합한다.
# step 바이너리 없음, 에피소드 random effect 없음, 전이는 random effect. 같은 식을 원값과 표준화 값으로 한 번씩 적합한다.
#
#     raw (원값)      y   ~ 1 + Euclid_dist + (1 | transition)
#     z   (표준화)    y_z ~ 1 + Euclid_z    + (1 | transition)     표준화 기준 = task 의 t* drop 행 전체 (성공 + 실패)
#     zg  (표준화)    y_zg ~ 1 + Euclid_zg  + (1 | transition)     표준화 기준 = 그 적합에 들어간 행 (task × 집단). 성공과 실패의 계수 단위가 다르다.
#
#     자료         t* drop 에피소드의 t* 전이 한 행만 (한 행 = 에피소드 하나).
#                  t* = 에피소드 안에서 ΔP 가 가장 작은 전이.  t* drop = t* 에서 P_{t*−1} ≥ 0.5 이고 P_{t*} < 0.5.
#     y            = −(log P_t* − log P_{t*−1}).  P_k = status probe 가 스텝 k 로 낸 P(성공), [EPS, 1] 로 자른 뒤 log (EPS = 1e-4).  P(성공) 이 떨어지면 y > 0.
#     Euclid_dist  = ‖v_t* − v_{t*−1}‖  (t* 전이의 거리)
#                    y 와 Euclid_dist 는 같은 전이 하나 (t*−1 → t*) 에서 나온 값이다.
#     y_z, Euclid_z = (값 − 평균) / 표준편차.  평균과 표준편차는 그 task 의 t* drop 행 전체 (성공 + 실패) 로 구한다.
#                    성공 적합과 실패 적합이 같은 평균, 같은 표준편차를 쓰므로 두 계수의 단위가 같다.
#     (1 | transition) = t* 가 어느 전이 (1→2, 2→3, …) 인가에 따른 y 높이를 random effect 로 둔다.
#     계수  raw: 거리가 1 늘 때 y 가 느는 양.   z: 거리가 1 sd 늘 때 y 가 몇 sd 느는가 (sd 는 task 의 t* drop 행 전체의 것).   계수 > 0 이면 많이 움직일수록 P(성공) 이 더 떨어진다.
#     p 는 lmerTest 의 Satterthwaite t 검정.  probe 값이 있는 test 에피소드.  task 마다, 집단 (실패 / 성공) 마다 따로 적합.
#
#     성공·실패 계수의 차이 검정 (step_lmm_diff.csv):  H0: β_실패 = β_성공.
#         diff = β_실패 − β_성공,  se_diff = sqrt(se_실패² + se_성공²),  z = diff / se_diff,  p = 2·(1 − Φ(|z|)) (양측).
#         두 적합은 서로 다른 에피소드라 독립으로 둔다.  raw 와 z 는 task 안에서 같은 상수로 단위만 바꾼 것이라 z, p 가 같다.
#
# 입력  <raw>/<dataset>_{success, failure}.csv
# 출력  <out>/model_delta_v2/step_lmm.csv
#       (task, group, scale, term, beta, se, df, t, p, n_rows, n_transition, var_transition, var_resid, singular, y_mean, y_sd, dist_mean, dist_sd, z_y_mean, z_y_sd, z_dist_mean, z_dist_sd, warnings)
#       <out>/model_delta_v2/step_lmm_diff.csv   (task, scale, beta_failure, se_failure, n_failure, beta_success, se_success, n_success, diff, se_diff, z, p)
#       y_mean … dist_sd = 그 적합에 들어간 행의 값.  z_… = 표준화에 쓴 값 (task 의 t* drop 행 전체).
#
# Usage (레포 루트)   Rscript analysis/S_F_probing/statistics_analysis/Step_LMM/src/step_lmm.R [모델]      (test/namung/model_delta_v2.R 를 옮긴 것. 모델은 config.R)

suppressMessages(library(lme4))
source("analysis/config.R"); P <- paths(model_arg())
out <- P$step_lmm; dir.create(out, recursive = TRUE, showWarnings = FALSE)
TSEL <- c(plan = 5, decompose = 5, gsmplus = 4, gsm8k = 4); TASKS <- names(TSEL); EPS <- 1e-4
FORM <- list(raw = y ~ 1 + Euclid_dist + (1 | transition), z = y_z ~ 1 + Euclid_z + (1 | transition), zg = y_zg ~ 1 + Euclid_zg + (1 | transition))

fit <- function(ds, g, x, sc, Z) {   # Z = 표준화에 쓰는 평균과 표준편차 (task 의 t* drop 행 전체)
  x <- droplevels(x); x$y_z <- (x$y - Z$y_mean) / Z$y_sd; x$Euclid_z <- (x$Euclid_dist - Z$dist_mean) / Z$dist_sd
  x$y_zg <- (x$y - mean(x$y)) / sd(x$y); x$Euclid_zg <- (x$Euclid_dist - mean(x$Euclid_dist)) / sd(x$Euclid_dist)   # 집단별 표준화
  w <- character(0)
  m <- withCallingHandlers(lmerTest::lmer(FORM[[sc]], x, REML = TRUE),
                           warning = function(e) { w <<- c(w, conditionMessage(e)); invokeRestart("muffleWarning") }, message = function(e) invokeRestart("muffleMessage"))
  s <- coef(summary(m)); v <- as.data.frame(VarCorr(m)); tm <- setdiff(rownames(s), "(Intercept)")
  data.frame(task = ds, group = g, scale = sc, term = tm, beta = s[tm, 1], se = s[tm, 2], df = s[tm, 3], t = s[tm, 4], p = s[tm, 5],
             n_rows = nrow(x), n_transition = nlevels(x$transition), var_transition = v$vcov[v$grp == "transition"], var_resid = v$vcov[v$grp == "Residual"],
             singular = isSingular(m), y_mean = mean(x$y), y_sd = sd(x$y), dist_mean = mean(x$Euclid_dist), dist_sd = sd(x$Euclid_dist),
             z_y_mean = Z$y_mean, z_y_sd = Z$y_sd, z_dist_mean = Z$dist_mean, z_dist_sd = Z$dist_sd,
             warnings = paste(unique(w), collapse = " | "), row.names = NULL)
}

R <- NULL
for (ds in TASKS) {
  d <- do.call(rbind, lapply(c("success", "failure"), function(g) { x <- read.csv(file.path(P$raw, paste0(ds, "_", g, ".csv"))); x$group <- g; x }))
  d <- d[d$T == TSEL[[ds]] & !is.na(d$p_success), ]; d <- d[order(d$episode, d$step), ]; rownames(d) <- NULL
  d$P_prev <- ave(d$p_success, d$episode, FUN = function(v) c(NA, head(v, -1)))
  d <- d[d$step >= 2 & !is.na(d$P_prev) & !is.na(d$Euclid_dist), ]
  d$dP <- d$p_success - d$P_prev
  d$y <- log(pmax(d$P_prev, EPS)) - log(pmax(d$p_success, EPS))
  d$transition <- factor(paste0(d$step - 1, "→", d$step))
  # 에피소드별 t* (ΔP 가 가장 작은 전이) 와 t* drop 여부
  ep <- do.call(rbind, lapply(split(d, d$episode), function(e) { i <- which.min(e$dP)
    data.frame(episode = e$episode[1], group = e$group[1], tstep = e$step[i], clear = e$dP[i] < 0 & e$P_prev[i] >= 0.5 & e$p_success[i] < 0.5) }))
  ca <- ep[ep$clear, ]; xa <- d[paste(d$episode, d$step) %in% paste(ca$episode, ca$tstep), ]   # task 의 t* drop 행 전체 (성공 + 실패)
  Z <- list(y_mean = mean(xa$y), y_sd = sd(xa$y), dist_mean = mean(xa$Euclid_dist), dist_sd = sd(xa$Euclid_dist))
  for (g in c("failure", "success")) {
    x <- xa[xa$group == g, ]
    for (sc in names(FORM)) R <- rbind(R, fit(ds, g, x, sc, Z))
    cat(sprintf("[v2] %-10s %-8s t* drop %5d rows\n", ds, g, nrow(x)))
  }
}
write.csv(R, file.path(out, "step_lmm.csv"), row.names = FALSE)
# 성공·실패 계수의 차이 검정
DF <- do.call(rbind, lapply(TASKS, function(ds) do.call(rbind, lapply(c("raw", "z"), function(sc) {   # zg 는 두 집단의 단위가 달라 차이 검정을 하지 않는다
  f <- R[R$task == ds & R$scale == sc & R$group == "failure", ]; s <- R[R$task == ds & R$scale == sc & R$group == "success", ]
  dd <- f$beta - s$beta; sd_ <- sqrt(f$se^2 + s$se^2)
  data.frame(task = ds, scale = sc, beta_failure = f$beta, se_failure = f$se, n_failure = f$n_rows, beta_success = s$beta, se_success = s$se, n_success = s$n_rows,
             diff = dd, se_diff = sd_, z = dd / sd_, p = 2 * pnorm(-abs(dd / sd_))) }))))
write.csv(DF, file.path(out, "step_lmm_diff.csv"), row.names = FALSE)
options(width = 250); print(R[, 1:22], digits = 4); print(DF, digits = 4)
cat("saved →", out, "\n")
