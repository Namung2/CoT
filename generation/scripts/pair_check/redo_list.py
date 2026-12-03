"""쌍 수집 결과에서 깨진 출력(truncated / eval_error / unparsed)을 정리한다: 다시 뽑을 문항 목록을 만들고, --drop-junk 면 그 줄들을 파일에서 지운다.

gen_pair.py 는 깨진 출력을 이렇게 다뤘다.
  - ref 가 깨진 출력이면 그 문항은 통째로 건너뛴다 (쌍 없음).
  - 새로 뽑은 샘플이 깨진 출력이면 버리지만 뽑기 횟수는 소모한다.
그래서 깨진 출력 때문에 쌍을 못 만든 문항이 두 종류 있다. 이 스크립트가 그 목록을 만든다.
  redo_kind = "ref"    ref 가 깨진 출력인 문항. ref 부터 다시 뽑아야 한다.
  redo_kind = "draws"  ref 는 멀쩡하고 쌍이 없는데, 뽑은 샘플 중 깨진 출력이 있는 문항. 그 개수(need)만큼 다시 뽑는다.
이미 쌍이 있는 문항, 깨진 출력 없이 횟수를 다 쓴 문항, 한 번도 안 뽑은 문항은 목록에 넣지 않는다.

분류는 classify.classify 를 그대로 쓴다 (gen_pair.py 와 같은 기준). sample_class 열이 없는 줄(ref 만 있는 파일)도 같은 함수로 분류한다.

입력 (--dir 아래, 기본 generation/trajectory/llama3.1-8b)
    plan       pair/plan*_pair_t*.jsonl, plan_no_thinking_rest.jsonl
    decompose  pair/decompose*.jsonl
    gsm8k      pair/gsm8k*_pair_t*.jsonl
    gsmplus    pair/gsmplus*_pair_t*.jsonl
출력
    <dir>/redo/<task>_redo_list.jsonl   줄 하나 = 문항 하나. ref 줄의 필드(prompt, optimal_action_seq, … 생성 결과 제외) +
                                        redo_kind, need, ref_class (kind=ref 면 null), next_idx (다음 sample_idx), old_ref_class,
                                        gold (GSM 정답), n_junk_draws
    깨진 ref 줄을 지우면 그 문항의 prompt 가 파일에서 사라지므로, 목록에 prompt 를 통째로 담아 둔다 (gen_pair_redo.py 는 이 목록만 읽는다).
--drop-junk
    목록을 쓴 뒤 입력 파일들을 깨진 출력 줄 없이 다시 쓴다 (임시 파일에 쓰고 바꿔치기). --also 로 준 파일도 같이 정리한다 (목록에는 넣지 않는다).
    지운 뒤에는 같은 파일로 목록을 다시 만들 수 없다 — 목록이 먼저 써졌는지 확인하고 지운다.

    python generation/scripts/pair_check/redo_list.py --task plan decompose gsm8k gsmplus                # 목록만
    python generation/scripts/pair_check/redo_list.py --task plan --drop-junk --also generation/trajectory/llama3.1-8b-t0/plan_no_thinking.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # generation/scripts (classify.py)
from classify import classify      # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
PATTERNS = {"plan": ["pair/plan*_pair_t*.jsonl", "plan_no_thinking_rest.jsonl"], "decompose": ["pair/decompose*.jsonl"],
            "gsm8k": ["pair/gsm8k*_pair_t*.jsonl"], "gsmplus": ["pair/gsmplus*_pair_t*.jsonl"]}
CLEAN = ("success", "clean_fail")
# 문항 목록에 담지 않는 필드: 생성 결과와 샘플별 표시
DROP = ("all_llm_output", "parsed_llm_output", "eval_result", "eval_error", "truncated", "output_token_ids", "temperature", "sampling_seed",
        "sample_idx", "from_ref", "ref_class", "sample_class", "is_pair", "ref_junk")


def rows(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield line, json.loads(line)


def build(task: str, files: list[Path], max_draws: int) -> tuple[list[dict], Counter]:
    Q = {}
    for path in files:
        for _, r in rows(path):
            key, cls = (r["env_name"], r["env_seed"]), classify(r)
            q = Q.setdefault(key, dict(ref=None, ref_cls=None, pair=False, junk=0, max_idx=0, gold=None, seen=set()))
            slot = (r.get("from_ref"), r.get("sample_idx"), r.get("sampling_seed"), r.get("temperature"))
            dup = slot in q["seen"]          # 같은 뽑기가 여러 파일에 있으면 (재시도 파일, 파생 파일) 한 번만 센다
            q["seen"].add(slot)
            if r.get("from_ref") in (True, None):                    # ref 줄 (ref 만 있는 파일은 from_ref 열이 없다)
                q["ref"], q["ref_cls"] = r, cls
            elif cls not in CLEAN and not dup:
                q["junk"] += 1
            q["pair"] = q["pair"] or bool(r.get("is_pair"))
            q["max_idx"] = max(q["max_idx"], r.get("sample_idx") or 0)
            if isinstance(r.get("eval_result"), dict) and r["eval_result"].get("gold") is not None:
                q["gold"] = r["eval_result"]["gold"]
    out, stat = [], Counter()
    for key, q in sorted(Q.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        if q["ref"] is None:
            stat["no_ref_row"] += 1
            continue
        if q["ref_cls"] not in CLEAN:
            kind, need, ref_class = "ref", max_draws, None
        elif not q["pair"] and q["junk"] > 0:
            kind, need, ref_class = "draws", q["junk"], q["ref_cls"]
        else:
            stat["pair" if q["pair"] else ("never_drawn" if q["max_idx"] == 0 else "no_pair_no_junk")] += 1
            continue
        if task in ("gsm8k", "gsmplus") and q["gold"] is None:
            stat["no_gold"] += 1
            continue
        stat[f"redo_{kind}"] += 1
        stat[f"need_{kind}"] += need
        out.append({**{k: v for k, v in q["ref"].items() if k not in DROP}, "redo_kind": kind, "need": need, "ref_class": ref_class,
                    "old_ref_class": q["ref_cls"], "next_idx": q["max_idx"] + 1, "n_junk_draws": q["junk"], "gold": q["gold"]})
    stat["questions"] = len(Q)
    return out, stat


def drop_junk(path: Path) -> tuple[int, int]:
    tmp, kept, dropped = path.with_suffix(path.suffix + ".tmp"), 0, 0
    with tmp.open("w", encoding="utf-8") as f:
        for line, r in rows(path):
            if classify(r) in CLEAN:
                f.write(line if line.endswith("\n") else line + "\n")
                kept += 1
            else:
                dropped += 1
    os.replace(tmp, path)
    return kept, dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", nargs="+", required=True, choices=list(PATTERNS))
    ap.add_argument("--dir", type=Path, default=ROOT / "generation" / "trajectory" / "llama3.1-8b")
    ap.add_argument("--max-draws", type=int, default=16, help="kind=ref 문항이 새 ref 를 얻은 뒤 반대 결과를 찾을 횟수 (need 에 적는다)")
    ap.add_argument("--drop-junk", action="store_true", help="목록을 쓴 뒤 입력 파일에서 깨진 출력 줄을 지운다")
    ap.add_argument("--also", type=Path, nargs="*", default=[], help="--drop-junk 때 같이 정리할 파일 (목록에는 넣지 않는다)")
    a = ap.parse_args()
    (a.dir / "redo").mkdir(exist_ok=True)
    for task in a.task:
        files = sorted(p for pat in PATTERNS[task] for p in a.dir.glob(pat))
        if not files:
            sys.exit(f"[{task}] 입력 파일이 없다: {a.dir}")
        out, stat = build(task, files, a.max_draws)
        dst = a.dir / "redo" / f"{task}_redo_list.jsonl"
        with dst.open("w", encoding="utf-8") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[{task}] files={[p.name for p in files]}")
        print(f"[{task}] {dict(sorted(stat.items()))} -> {dst} ({len(out)} 문항)")
        if a.drop_junk:
            if sum(1 for _ in dst.open(encoding="utf-8")) != len(out):
                sys.exit(f"[{task}] 목록이 제대로 써지지 않았다 — 지우지 않는다")
            for p in files:
                kept, dropped = drop_junk(p)
                print(f"[{task}] {p.name}: 남김 {kept}, 지움 {dropped}")
    if a.drop_junk:
        for p in a.also:
            kept, dropped = drop_junk(p)
            print(f"[also] {p}: 남김 {kept}, 지움 {dropped}")


if __name__ == "__main__":
    main()
