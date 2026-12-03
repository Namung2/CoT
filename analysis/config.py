"""분석 코드가 쓰는 경로를 모델 이름 하나로 정한다. 경로는 이 파일과 config.R 에만 적는다 (둘은 같은 값을 낸다).

    from config import paths
    P = paths("llama3.1-8b")

입력 (다른 단계가 만든 것)
    P["cache"]          inference/pct_cache.py 출력 루트            <cache>/<task>/<level>/<status>/<tag>/chunk_*.pt
    P["pred"]           predict/probing.py --label status 출력 루트  <pred>/<run>/test_pred.parquet
    P["pred_step"]      predict/probing.py --label step 출력 루트
    P["pred_step_run"]  {dataset: step probe run 이름}  (모델마다 다를 수 있다 → PRED_STEP_BY_MODEL)
    P["transition"]     metric/transition/table.py 출력 루트        <transition>/<dataset>/table_{long,wide}.parquet
    P["distance_test"]  metric/pointwise/distance_test.py 출력 루트 <distance_test>/<dataset>/per_episode.csv
    P["within_step"]    metric/formation/within_step.py 출력 루트   <within_step>/<dataset>/within_step{,_pos}.parquet

결과 (analysis/ 아래. <모델> 폴더로 나눈다)
    P["raw"]            S_F_probing/raw/<모델>                                  status probe 쪽 raw 표 (csv)
    P["episode_logit"]  S_F_probing/statistics_analysis/Episode_Logit/<모델>
    P["step_lmm"]       S_F_probing/statistics_analysis/Step_LMM/<모델>
    P["tstar"]          S_F_probing/statistics_analysis/tstar_drop/<모델>       (probe_table/, tstar_align/)
    P["step_raw"]       step_probing/raw/<모델>                                 step probe 쪽 raw 표 (csv)
    P["formation"]      step_probing/statistics_analysis/<모델>

모델을 추가하려면 MODELS 에 한 항목을 넣고 config.R 의 MODELS 에도 이름을 넣는다.
환경변수 ANALYSIS_OUT 을 주면 결과만 analysis/ 대신 그 폴더 아래에 같은 구조로 쓴다 (기존 결과를 덮어쓰지 않고 대조할 때).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/dataset/cot")                      # 읽기 전용

MODELS = {
    "qwen3-32b": dict(cache=DATA / "latent/pct_vectors", pred=DATA / "predict/output", pred_step=ROOT / "predict/output",
                      transition=ROOT / "metric/transition/output",
                      distance_test=DATA / "metric/pointwise/output/distance_test", within_step=ROOT / "metric/formation/output"),
    "llama3.1-8b": dict(cache=ROOT / "latent/pct_vectors_llama3.1-8b", pred=ROOT / "predict/output/llama3.1-8b",
                        pred_step=ROOT / "predict/output/llama3.1-8b",
                        transition=ROOT / "metric/transition/output_llama3.1-8b",
                        distance_test=ROOT / "metric/pointwise/output_llama3.1-8b/distance_test", within_step=ROOT / "metric/formation/output_llama3.1-8b"),
}
DEFAULT_MODEL = "qwen3-32b"

DATASETS = ("plan", "decompose", "gsmplus", "gsm8k")
TSEL = {"plan": 5, "decompose": 5, "gsmplus": 4, "gsm8k": 4}          # 통계 모델에 쓰는 스텝 수 T
# status probe run (마지막 토큰) 과 step probe run (q% 위치). 모델이 달라도 run 이름은 같다.
PRED = {"plan": "plan_status_notitle_last_token", "decompose": "decompose_status_notitle_last_token",
        "gsm8k": "gsm8k_status_last_token", "gsmplus": "gsmplus_status_last_token"}
PRED_STEP = {"plan": "plan_step_notitle_pct", "decompose": "decompose_step_notitle_pct", "gsmplus": "gsmplus_step_sw_pct", "gsm8k": "gsm8k_step_pct"}
# step probe run 이름이 모델마다 다른 곳만 적는다. paths(model)["pred_step_run"] 이 PRED_STEP 에 이것을 덮어쓴 표다.
# llama3.1-8b gsm8k: --status-weight 를 붙여 돌렸다 (status probe 와 test 문항을 맞추려고. 없으면 split 함수가 달라 test 가 어긋난다).
PRED_STEP_BY_MODEL = {"llama3.1-8b": {"gsm8k": "gsm8k_step_sw_pct"}}
CACHE = {"plan": ["plan/CustomBabyAI-GoToRedBall-Small-4Dists-v0"], "decompose": ["decompose/BabyAI-GoTo-v0"],
         "gsmplus": ["gsmplus/gsmplus-test"], "gsm8k": ["gsm8k/gsm8k-test", "gsm8k/gsm8k-train"]}


def paths(model: str = DEFAULT_MODEL) -> dict:
    if model not in MODELS:
        raise SystemExit(f"모르는 모델: {model}  (있는 것: {', '.join(MODELS)})")
    P = dict(MODELS[model], model=model, pred_step_run={**PRED_STEP, **PRED_STEP_BY_MODEL.get(model, {})})
    base = Path(os.environ.get("ANALYSIS_OUT") or ROOT / "analysis")
    sf, sp = base / "S_F_probing", base / "step_probing"
    P.update(raw=sf / "raw" / model, episode_logit=sf / "statistics_analysis/Episode_Logit" / model, step_lmm=sf / "statistics_analysis/Step_LMM" / model,
             tstar=sf / "statistics_analysis/tstar_drop" / model, step_raw=sp / "raw" / model, formation=sp / "statistics_analysis" / model)
    return P


def add_model_arg(ap):
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=list(MODELS))
    return ap


def paths_from_argv() -> dict:
    """인자 없이 돌리던 스크립트용: python <script>.py [모델]. 모델을 주지 않으면 DEFAULT_MODEL."""
    import sys
    return paths(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL)
