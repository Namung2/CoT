"""pair_check/merge.py 의 합친 파일에서 문항마다 성공 1줄 + 실패 1줄을 골라 inference/extract.py 입력 파일을 만든다.

extract.py 는 같은 status 안에서 env_seed 가 겹치면 멈춘다. 그래서 문항당 성공 1줄, 실패 1줄만 넣는다 (extract.py 는 고치지 않는다).
스텝 수(T)로는 거르지 않는다 — 분석 단계에서 거른다. 다만 --passing-only 에서는 같은 T 의 쌍을 먼저 고른다 (아래).

고르는 규칙 (문항마다, 합친 파일의 줄 순서 = 기준 샘플 먼저, 그다음 sampling_seed 순)
    1. same_run   방향이 S2F / F2S 인 줄 중 처음 것(unparsed 가 아닌 것 우선)과, 그 줄과 같은 원본 파일에 있는 기준 샘플.
    2. cross_run  1 이 없으면 처음 나온 success 줄 + 처음 나온 실패 줄 (clean_fail 우선, 없으면 unparsed).
추가하는 키  pair_pick ("same_run" | "cross_run")

--passing-only
    extract.py 가 구조 규칙으로 건너뛰는 줄 (스텝 수 불일치, 짧은 스텝, 종료 표시 없음 …) 을 먼저 뺀 뒤 고른다.
    남은 줄에 성공과 실패가 하나씩 없으면 그 문항은 넣지 않는다 — 넣은 문항은 성공과 실패가 둘 다 추출된다.
    건너뛰는지와 스텝 수는 extract.EpisodeExtractor.process 를 그대로 돌려서 본다 (hidden state 계산만 빈 텐서로 바꾼다. 토크나이저만 쓰고 GPU 는 필요 없다).
    결과는 <merged>/<name>.extract_skip.jsonl 에 저장하고, 파일이 있고 모든 줄을 덮으면 다시 계산하지 않는다
    (줄 하나 = {env_seed, output_sha1, extract_skipped, n_steps}).

    같은 T 먼저: 성공과 실패의 스텝 수 T 가 같은 쌍을 먼저 찾는다. 위 규칙 1, 2 를 T 가 같은 줄끼리만 놓고 적용한다.
        순서  ① T = --prefer-t 의 값 (기본 gsm8k, gsmplus 4 = 분석에서 쓰는 T)  ② 그 값에 가까운 T 부터 (같은 거리면 작은 T)  ③ 같은 T 의 쌍이 없으면 T 를 보지 않고 규칙 1, 2.
    추가하는 키  n_steps (그 줄의 T), pair_same_T (쌍의 두 줄의 T 가 같으면 true)
    --only-prefer-t: ① 만 한다. --prefer-t 에 있는 task 는 성공과 실패가 둘 다 그 T 인 쌍만 넣고, 그런 쌍이 없는 문항은 넣지 않는다.

출력  <out>/plan_no_thinking.jsonl  decompose_no_thinking.jsonl  gsm8k_test.jsonl  gsm8k_train.jsonl  gsmplus_test.jsonl

    python generation/scripts/pair_check/pick.py --merged generation/trajectory/llama3.1-8b/merged --out generation/trajectory/llama3.1-8b/extract --passing-only --only-prefer-t
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = {"plan": "plan_no_thinking", "decompose": "decompose_no_thinking", "gsm8k_test": "gsm8k_test", "gsm8k_train": "gsm8k_train", "gsmplus_test": "gsmplus_test"}
TASK = {"plan": "plan", "decompose": "decompose", "gsm8k_test": "gsm8k", "gsm8k_train": "gsm8k", "gsmplus_test": "gsmplus"}
OPP = {"S2F": "success", "F2S": "clean_fail"}          # 방향 → 기준 샘플의 결과
_EXT = {}


def row_key(r: dict) -> tuple:
    return r["env_seed"], hashlib.sha1((r["all_llm_output"] or "").encode()).hexdigest()


def _skip(args) -> list:
    """줄마다 (extract.py 의 건너뛰는 사유 — 추출되는 줄은 None, 스텝 수)."""
    task, model, lines = args
    if task not in _EXT:
        sys.path.insert(0, str(ROOT / "inference"))
        import torch
        import extract as X
        torch.set_num_threads(1)

        class NoModel(X.Encoder):
            def hidden(self, ids):
                return torch.empty((len(ids), 1))
        _EXT[task] = X.EpisodeExtractor(task, encoder=NoModel(model))
    out = []
    for l in lines:
        meta = _EXT[task].process(json.loads(l), "x")[0]
        out.append((meta.get("extract_skipped"), meta.get("n_steps")))
    return out


def skip_table(merged: Path, name: str, lines: list[str], rows: list[dict], model: str, procs: int) -> dict:
    """(env_seed, output_sha1) → (건너뛰는 사유, 스텝 수). 저장된 파일이 모든 줄을 덮으면 그것을 읽는다."""
    cache, keys = merged / f"{name}.extract_skip.jsonl", [row_key(r) for r in rows]
    if cache.exists():
        with cache.open(encoding="utf-8") as f:
            tab = {(c["env_seed"], c["output_sha1"]): (c["extract_skipped"], c["n_steps"]) for c in map(json.loads, f)}
        if all(k in tab for k in keys):
            print(f"{name}: 저장된 결과를 읽음 ({cache.name})", flush=True)
            return tab
    with Pool(procs) as pool:
        res = [x for part in pool.imap(_skip, [(TASK[name], model, lines[i:i + 500]) for i in range(0, len(lines), 500)]) for x in part]
    tab = dict(zip(keys, res))
    with cache.open("w", encoding="utf-8") as f:
        for (seed, sha), (why, n) in tab.items():
            f.write(json.dumps(dict(env_seed=seed, output_sha1=sha, extract_skipped=why, n_steps=n)) + "\n")
    return tab


def pick(rs: list[dict]) -> tuple[list[dict] | None, str]:
    """규칙 1 (same_run), 2 (cross_run). 성공과 실패가 하나씩 없으면 (None, "no_pair")."""
    if not any(r["sample_class"] == "success" for r in rs) or all(r["sample_class"] == "success" for r in rs):
        return None, "no_pair"
    cands = [r for r in rs if r["pair_dir"] in OPP]
    cands.sort(key=lambda r: r["sample_class"] == "unparsed")          # 안정 정렬: unparsed 를 뒤로
    for r in cands:
        src = r["base_info"][0]["source"]
        base = [b for b in rs if b["pair_dir"] == "base" and src in b["source_files"] and b["sample_class"] == OPP[r["pair_dir"]]]
        if base:
            return [base[0], r], "same_run"
    s = [r for r in rs if r["sample_class"] == "success"]
    f = sorted((r for r in rs if r["sample_class"] != "success"), key=lambda r: r["sample_class"] == "unparsed")
    return [s[0], f[0]], "cross_run"


def pick_same_t(rs: list[dict], prefer: int | None, only: bool = False) -> tuple[list[dict] | None, str]:
    """T 가 같은 줄끼리만 놓고 pick 을 적용한다. prefer 에 가까운 T 부터. 같은 T 의 쌍이 없으면 T 를 보지 않고 pick.
    only 이고 prefer 가 있으면 T = prefer 인 줄만 본다 (그 T 의 쌍이 없으면 (None, "no_pair"))."""
    if only and prefer is not None:
        return pick([r for r in rs if r["n_steps"] == prefer])
    ts = sorted({r["n_steps"] for r in rs}, key=lambda t: (abs(t - prefer), t) if prefer is not None else t)
    for t in ts:
        rows, how = pick([r for r in rs if r["n_steps"] == t])
        if rows is not None:
            return rows, how
    return pick(rs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merged", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--passing-only", action="store_true", help="extract.py 가 건너뛰는 줄을 빼고, 같은 T 의 쌍을 먼저 고른다")
    ap.add_argument("--prefer-t", type=json.loads, default={"gsm8k": 4, "gsmplus": 4}, help="--passing-only: task 별로 먼저 찾을 T (JSON)")
    ap.add_argument("--only-prefer-t", action="store_true", help="--passing-only: --prefer-t 에 있는 task 는 그 T 의 쌍만 넣는다")
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct", help="--passing-only: 토크나이저를 읽을 모델 (추출할 모델)")
    ap.add_argument("--procs", type=int, default=14)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, dst in OUT.items():
        with (a.merged / f"{name}.jsonl").open(encoding="utf-8") as f:      # 줄바꿈(\n) 으로만 자른다 — splitlines 는 출력 안의 특수 문자에서도 자른다
            lines = [l for l in f if l.strip()]
        rows = [json.loads(l) for l in lines]
        Q, n = defaultdict(list), Counter()
        if a.passing_only:
            tab = skip_table(a.merged, name, lines, rows, a.model, a.procs)
        for r in rows:
            Q[r["env_seed"]]            # 건너뛴 줄만 있는 문항도 센다
            if a.passing_only:
                why, r["n_steps"] = tab[row_key(r)]
                if why is not None:
                    n["skip_rows"] += 1
                    continue
            Q[r["env_seed"]].append(r)
        n_q = 0
        with (a.out / f"{dst}.jsonl").open("w", encoding="utf-8") as f:
            for seed in sorted(Q):
                picked, how = pick_same_t(Q[seed], a.prefer_t.get(TASK[name]), a.only_prefer_t) if a.passing_only else pick(Q[seed])
                if picked is None:
                    n["dropped_questions"] += 1
                    continue
                assert {("S" if r["sample_class"] == "success" else "F") for r in picked} == {"S", "F"}, seed
                n_q += 1
                n[how] += 1
                extra = {"pair_pick": how}
                if a.passing_only:
                    extra["pair_same_T"] = picked[0]["n_steps"] == picked[1]["n_steps"]
                    n[f"same_T_{extra['pair_same_T']}"] += 1
                    if extra["pair_same_T"]:
                        n[f"pair_T={picked[0]['n_steps']}"] += 1
                for r in picked:
                    n[r["sample_class"]] += 1
                    n[f"temp_{r.get('temperature')}"] += 1
                    f.write(json.dumps({**r, **extra}, ensure_ascii=False) + "\n")
        print(f"{dst}: 문항 {n_q} / {len(Q)}  줄 {2 * n_q}  {dict(sorted(n.items()))}", flush=True)


if __name__ == "__main__":
    main()
