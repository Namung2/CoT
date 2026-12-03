#!/usr/bin/env Rscript
# Episode-Logit (에피소드 단위, 단순 로지스틱 회귀): (1 | task) 를 떼고 task 마다 따로.
#     success ~ L + tortuosity + mean_theta                      glm, binomial
#
# t* 의 종류: 에피소드별 t* (ΔP 가 가장 작은 전이) 와 그 종류별 에피소드 수. 모델은 적합하지 않는다.
#     P_k   = status probe 가 스텝 k 의 v_k 로 낸 P(성공). probe 값이 있는 test 에피소드.
#     drop  = t* 에서 P_{t*−1} ≥ 0.5 이고 P_{t*} < 0.5 (0.5 = probe 의 판정 경계. 모든 task 에 같은 기준)
#
# step 바이너리 (stepA→B) 가 들어간 Step-LMM 과 t* drop 회귀는 삭제했다 (2026-11-23). 거리 항만 쓰는 식은 model_delta_v2.R.
#
# 입력  <raw>/<dataset>_{metrics, success, failure}.csv
# 출력  <out>/model_delta/episode_logit_coef.csv      (task, term, beta, se, z, p, n_success, n_fail)
#       <out>/model_delta/tstar_type.csv  (task, group, n_episode, n_tstar, n_clear, n_floor, n_small)       t* 의 종류별 에피소드 수 (n_clear = drop)
#
# Usage (레포 루트)   Rscript analysis/S_F_probing/statistics_analysis/Episode_Logit/src/episode_logit.R [모델]      (test/namung/model_delta.R 를 옮긴 것. 모델은 config.R)

source("analysis/config.R"); P <- paths(model_arg())
out <- P$episode_logit; dir.create(out, recursive = TRUE, showWarnings = FALSE)
TSEL <- c(plan = 5, decompose = 5, gsmplus = 4, gsm8k = 4); TASKS <- names(TSEL)

# ---------------------------------------------------------------- Episode-Logit: task 별 로지스틱 회귀
BC <- NULL
for (ds in TASKS) {
  d <- read.csv(file.path(P$raw, paste0(ds, "_metrics.csv"))); d <- d[d$T == TSEL[[ds]], ]; d$success <- d$status
  s <- coef(summary(glm(success ~ L + tortuosity + mean_theta, d, family = binomial)))
  for (x in c("L", "tortuosity", "mean_theta"))
    BC <- rbind(BC, data.frame(task = ds, term = x, beta = s[x, 1], se = s[x, 2], z = s[x, 3], p = s[x, 4], n_success = sum(d$success == 1), n_fail = sum(d$success == 0)))
}
write.csv(BC, file.path(out, "episode_logit_coef.csv"), row.names = FALSE); print(BC, digits = 4)

# ---------------------------------------------------------------- t* 의 종류
TT <- NULL
for (ds in TASKS) {
  d <- do.call(rbind, lapply(c("success", "failure"), function(g) { x <- read.csv(file.path(P$raw, paste0(ds, "_", g, ".csv"))); x$group <- g; x }))
  d <- d[d$T == TSEL[[ds]] & !is.na(d$p_success), ]; d <- d[order(d$episode, d$step), ]; rownames(d) <- NULL
  d$P_prev <- ave(d$p_success, d$episode, FUN = function(v) c(NA, head(v, -1)))
  d <- d[d$step >= 2 & !is.na(d$P_prev) & !is.na(d$Euclid_dist), ]
  d$dP <- d$p_success - d$P_prev
  # 에피소드별 t* (ΔP 가 가장 작은 전이) 와 그 종류
  ep <- do.call(rbind, lapply(split(d, d$episode), function(e) { i <- which.min(e$dP)
    data.frame(episode = e$episode[1], group = e$group[1], tstep = e$step[i], has = e$dP[i] < 0, clear = e$dP[i] < 0 & e$P_prev[i] >= 0.5 & e$p_success[i] < 0.5,
               floor = e$dP[i] < 0 & e$P_prev[i] < 0.1, small = e$dP[i] < 0 & e$dP[i] > -0.1) }))
  for (g in c("failure", "success")) { e <- ep[ep$group == g, ]
    TT <- rbind(TT, data.frame(task = ds, group = g, n_episode = nrow(e), n_tstar = sum(e$has), n_clear = sum(e$clear), n_floor = sum(e$floor), n_small = sum(e$small))) }
}
write.csv(TT, file.path(out, "tstar_type.csv"), row.names = FALSE); print(TT)
cat("saved →", out, "\n")
