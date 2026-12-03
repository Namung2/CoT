# 분석 코드가 쓰는 결과 경로를 모델 이름 하나로 정한다. config.py 와 같은 값이다 (경로는 이 두 파일에만 적는다).
#
#     source("analysis/config.R")              레포 루트에서 Rscript 로 돌린다
#     P <- paths(model_arg())                  Rscript <script>.R [모델]   모델을 주지 않으면 qwen3-32b
#     P$raw            S_F_probing/raw/<모델>
#     P$episode_logit  S_F_probing/statistics_analysis/Episode_Logit/<모델>
#     P$step_lmm       S_F_probing/statistics_analysis/Step_LMM/<모델>
#     P$tstar          S_F_probing/statistics_analysis/tstar_drop/<모델>
#     P$step_raw       step_probing/raw/<모델>
#     P$formation      step_probing/statistics_analysis/<모델>
# 환경변수 ANALYSIS_OUT 을 주면 analysis/ 대신 그 폴더 아래에 같은 구조로 쓴다 (기존 결과를 덮어쓰지 않고 대조할 때).

MODELS <- c("qwen3-32b", "llama3.1-8b")
DEFAULT_MODEL <- "qwen3-32b"
TSEL <- c(plan = 5, decompose = 5, gsmplus = 4, gsm8k = 4)          # 통계 모델에 쓰는 스텝 수 T

model_arg <- function() { a <- commandArgs(trailingOnly = TRUE); if (length(a) >= 1) a[1] else DEFAULT_MODEL }

paths <- function(model = DEFAULT_MODEL) {
  if (!model %in% MODELS) stop("모르는 모델: ", model, "  (있는 것: ", paste(MODELS, collapse = ", "), ")")
  base <- Sys.getenv("ANALYSIS_OUT"); if (!nzchar(base)) base <- "analysis"
  sf <- file.path(base, "S_F_probing"); sp <- file.path(base, "step_probing"); st <- file.path(sf, "statistics_analysis")
  list(model = model, raw = file.path(sf, "raw", model), episode_logit = file.path(st, "Episode_Logit", model), step_lmm = file.path(st, "Step_LMM", model),
       tstar = file.path(st, "tstar_drop", model), step_raw = file.path(sp, "raw", model), formation = file.path(sp, "statistics_analysis", model))
}
