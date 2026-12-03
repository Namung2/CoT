# State formation 통계 모델: 실패 에피소드에서 step 이 덜 형성되는가.
#
#   y = −log P(step)          P(step) = step probe 의 자기 step 분류기가 낸 확률. 자기 step 으로 덜 읽힐수록 y 가 크다.
#   한 행 = 에피소드 × step × 위치 (8개).  task 마다 따로 적합. 성공·실패 에피소드를 한 모델에 같이 넣는다.
#
#   공통:    y ~ 0 + step + pos + failure + (1 | episode)
#   step별:  y ~ 0 + step + pos + step:failure + (1 | episode)
#     step     범주형 고정 효과 (0 + 로 절편을 빼서 모든 step 이 들어간다)
#     pos      step 안의 위치, 범주형 (5 % 가 기준)
#     failure  실패 에피소드 1, 성공 0.  계수 > 0 이면 실패 에피소드에서 y 가 더 크다
#     (1 | episode)  에피소드마다의 기본 높이
#   p = Satterthwaite t 검정 (lmerTest).  p_interaction = 두 모델의 우도비 검정 (failure 의 효과가 step 마다 다른가).
#
# 입력  step_probing/raw/<모델>/formation_y.csv.gz   (test/namung/model_formation_prep.py)
# 출력  step_probing/statistics_analysis/<모델>/formation_coef.csv   (task, term, beta, se, df, t, p, n_rows, n_success, n_failure)
#       step_probing/statistics_analysis/<모델>/formation_step.csv   (task, step, beta, se, df, t, p, p_interaction)
#       step_probing/statistics_analysis/<모델>/formation_var.csv    (task, var_episode, var_resid, singular, warnings)
#
# Usage (레포 루트)   Rscript analysis/step_probing/statistics_analysis/src/formation.R [모델]      (test/namung/model_formation.R 를 옮긴 것. 모델은 config.R)
suppressMessages({library(lme4); library(lmerTest)})
source("analysis/config.R"); P <- paths(model_arg())
out <- P$formation; dir.create(out, recursive = TRUE, showWarnings = FALSE)
d <- read.csv(file.path(P$step_raw, "formation_y.csv.gz"))
d$failure <- 1 - d$status; d$step <- factor(d$step); d$pos <- factor(d$q)
C <- NULL; SL <- NULL; V <- NULL
for (ds in c("plan", "decompose", "gsmplus", "gsm8k")) {
  dd <- droplevels(d[d$task == ds, ]); w <- character(0)
  h <- function(e) { w <<- c(w, conditionMessage(e)); invokeRestart("muffleWarning") }
  m1 <- withCallingHandlers(lmerTest::lmer(y ~ 0 + step + pos + failure + (1 | episode), dd, REML = TRUE), warning = h)
  m2 <- withCallingHandlers(lmerTest::lmer(y ~ 0 + step + pos + step:failure + (1 | episode), dd, REML = TRUE), warning = h)
  a <- withCallingHandlers(suppressMessages(anova(m1, m2, refit = TRUE)), warning = h)
  s1 <- coef(summary(m1)); s2 <- coef(summary(m2)); vc <- as.data.frame(VarCorr(m1))
  C <- rbind(C, data.frame(task = ds, term = "failure", beta = s1["failure", 1], se = s1["failure", 2], df = s1["failure", 3], t = s1["failure", 4], p = s1["failure", 5],
                           n_rows = nrow(dd), n_success = length(unique(dd$episode[dd$failure == 0])), n_failure = length(unique(dd$episode[dd$failure == 1])), row.names = NULL))
  k <- grepl(":failure", rownames(s2))
  SL <- rbind(SL, data.frame(task = ds, step = as.integer(sub("step(\\d+):failure", "\\1", rownames(s2)[k])), beta = s2[k, 1], se = s2[k, 2], df = s2[k, 3], t = s2[k, 4], p = s2[k, 5],
                             p_interaction = a[2, "Pr(>Chisq)"], row.names = NULL))
  V <- rbind(V, data.frame(task = ds, var_episode = vc$vcov[1], var_resid = vc$vcov[2], singular = isSingular(m1), warnings = paste(unique(w), collapse = " | "), row.names = NULL))
  cat(ds, "done\n")
}
write.csv(C, file.path(out, "formation_coef.csv"), row.names = FALSE)
write.csv(SL, file.path(out, "formation_step.csv"), row.names = FALSE)
write.csv(V, file.path(out, "formation_var.csv"), row.names = FALSE)
options(width = 200); print(C); print(SL); print(V)
