"""샘플 한 줄의 분류 (success / clean_fail / truncated / eval_error / unparsed / no_label).
gen_pair.py, gen_pair_redo.py, pair_check/*.py 가 같이 쓴다. pilot_mixed.py 의 classify 를 그대로 옮긴 것이다.
"""
from __future__ import annotations

LABEL_PRIORITY = ("PR", "success", "CR")   # inference/extract.py 와 동일


def classify(r: dict) -> str:
    """샘플 한 줄 -> success / clean_fail / truncated / eval_error / unparsed / no_label."""
    if r.get("truncated"):
        return "truncated"
    if r.get("eval_error") is not None:
        return "eval_error"
    ev = r.get("eval_result") or {}
    for key in LABEL_PRIORITY:
        if key in ev:
            ok = bool(ev[key]) if key == "success" else ev[key] == 1
            if ok:
                return "success"
            # 빈 문자열/None 만 파싱 실패. 숫자 0 은 유효한 답이다 (GSM).
            return "unparsed" if r.get("parsed_llm_output") in (None, "") else "clean_fail"
    return "no_label"
