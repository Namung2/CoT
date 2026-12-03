#!/usr/bin/env Rscript
# Episode-Logit 의 쌍 버전 (조건부 로지스틱 회귀): 같은 문항의 성공 1 + 실패 1 을 한 층 (strata) 으로 묶는다. task 마다 따로.
#
#     success ~ L + tortuosity + mean_theta + strata(문항)
#         logit P(성공) = α_문항 + β·x.   "문항마다 성공이 정확히 하나" 를 조건으로 걸면 α_문항 이 약분되어 β 만 남는다.
#         1 : 1 쌍에서 조건부 우도는  Π_쌍 1 / (1 + exp(−β·(x_성공 − x_실패)))  이다.
#         이것은 Δx = x_성공 − x_실패 를 넣은 절편 없는 로지스틱 (반응이 전부 1) 의 우도와 같다. 그래서 glm 으로 적합한다
#         (cot-r 환경에 survival 패키지가 없다. survival::clogit(... + strata(문항)) 과 같은 β, se 가 나온다).
#     문항 = episode id 에서 status 를 뺀 것 (<task>/<level>/<env_seed>).  성공 1 + 실패 1 이 아닌 문항이 있으면 멈춘다.
#     값은 episode_logit.R 과 같은 원값 (표준화하지 않는다), 같은 T 층.
#
# 입력  S_F_probing/raw/<모델>/<dataset>_metrics.csv
# 출력  S_F_probing/statistics_analysis/Episode_Logit/<모델>/episode_clogit_coef.csv
#           (task, term, beta, se, z, p, n_pair)
#       S_F_probing/statistics_analysis/Episode_Logit/<모델>/episode_clogit_delta.csv
#           (task, term, n_pair, mean_s, mean_f, delta_mean, delta_sd, n_pos, n_neg, n_zero)      Δ = 성공 − 실패 (쌍마다)
#
# Usage (레포 루트)   Rscript analysis/S_F_probing/statistics_analysis/Episode_Logit/src/episode_clogit.R [모델]

source("analysis/config.R"); P <- paths(model_arg())
out <- P$episode_logit; dir.create(out, recursive = TRUE, showWarnings = FALSE)
TASKS <- names(TSEL); TERMS <- c("L", "tortuosity", "mean_theta")

BC <- NULL; DD <- NULL
for (ds in TASKS) {
  d <- read.csv(file.path(P$raw, paste0(ds, "_metrics.csv"))); d <- d[d$T == TSEL[[ds]], ]
  d$question <- sub("/(success|failure)/([^/]+)$", "/\\2", d$episode)
  s <- d[d$status == 1, c("question", TERMS)]; f <- d[d$status == 0, c("question", TERMS)]
  if (anyDuplicated(s$question) || anyDuplicated(f$question) || !setequal(s$question, f$question))
    stop(ds, ": 성공 1 + 실패 1 쌍이 아닌 문항이 있다 (이 식은 쌍 데이터에만 쓴다)")
  f <- f[match(s$question, f$question), ]
  dx <- as.data.frame(as.matrix(s[, TERMS]) - as.matrix(f[, TERMS])); dx$one <- 1
  m <- coef(summary(glm(one ~ 0 + L + tortuosity + mean_theta, dx, family = binomial)))
  for (x in TERMS) {
    BC <- rbind(BC, data.frame(task = ds, term = x, beta = m[x, 1], se = m[x, 2], z = m[x, 3], p = m[x, 4], n_pair = nrow(dx)))
    DD <- rbind(DD, data.frame(task = ds, term = x, n_pair = nrow(dx), mean_s = mean(s[[x]]), mean_f = mean(f[[x]]), delta_mean = mean(dx[[x]]), delta_sd = sd(dx[[x]]),
                               n_pos = sum(dx[[x]] > 0), n_neg = sum(dx[[x]] < 0), n_zero = sum(dx[[x]] == 0)))
  }
}
write.csv(BC, file.path(out, "episode_clogit_coef.csv"), row.names = FALSE); print(BC, digits = 4)
write.csv(DD, file.path(out, "episode_clogit_delta.csv"), row.names = FALSE); print(DD, digits = 4)
cat("saved →", out, "\n")
