"""한 모델의 쌍 수집 결과(원본 여러 파일)를 task 별 파일 하나로 합친다. 원본은 읽기만 한다.

넣는 줄
    같은 문항(task, env_name, env_seed)에 성공과 실패가 하나 이상씩 있는 문항의 success / clean_fail / unparsed 줄 전부.
    실패 = clean_fail 또는 unparsed (Qwen3 hidden state 에서 unparsed 가 failure 로 들어간 것과 같은 기준).
    truncated, eval_error 줄과 쌍이 없는 문항의 줄은 넣지 않는다.
중복
    같은 문항에서 temperature, sampling_seed, all_llm_output 이 모두 같은 줄은 한 번만 넣는다 (먼저 읽힌 파일의 줄).
추가하는 키
    sample_class      classify.classify 결과 (원래 있으면 그대로). success | clean_fail | unparsed
    source_files      이 줄이 있던 원본 파일 (--dirs 의 부모 폴더 기준 상대 경로) 목록
    pair_dir          기준 샘플(base, 문항마다 처음 뽑아 둔 줄)이면 "base". 다시 뽑은 줄이면 기준 샘플의 결과 → 이 줄의 결과: "S2F" | "F2S" | "S2S" | "F2F"  (S = success, F = clean_fail 또는 unparsed)
    base_temperature   다시 뽑은 줄: 그 실행에서 기준 샘플을 만든 temperature. 기준 샘플: 자기 temperature. 못 찾으면 null
    base_info          줄이 여러 원본 파일에 있으면 실행마다 기준 샘플이 다를 수 있다. 파일별로 {source, pair_dir, ref_class, base_temperature} 를 전부 적는다.
                      pair_dir, base_temperature 는 base_info[0] (먼저 읽힌 파일) 의 값이다.
그대로 두는 키 (from_ref, ref_class 의 ref 가 기준 샘플이다. gen_pair.py 가 쓴 이름이라 바꾸지 않는다)
    temperature (이 줄을 만든 temperature. 없던 줄은 없는 채로), from_ref / ref_class / is_pair / sample_idx (원본 실행 기준의 값)

기준 샘플 찾는 법 (base_temperature 용)
    같은 파일 안에서 그 문항의 기준 샘플 (from_ref 가 True 이거나 열이 없는 줄. 다시 뽑기 파일은 new_ref 줄).
    같은 파일에 없으면 (다시 뽑기의 redo_kind = "draws" 줄) 같은 최상위 폴더의 다른 파일에서 그 문항의 기준 샘플 중 결과가 ref_class 와 같은 것.
    후보의 temperature 가 둘 이상이면 null.

출력  <out>/plan.jsonl  decompose.jsonl  gsm8k_test.jsonl  gsm8k_train.jsonl  gsmplus_test.jsonl   (env_seed 순)

    python generation/scripts/pair_check/merge.py --dirs generation/trajectory/llama3.1-8b generation/trajectory/llama3.1-8b-t0 generation/trajectory/llama3.1-8b-t1 \
        --out generation/trajectory/llama3.1-8b/merged
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # generation/scripts (classify.py)
from classify import classify      # noqa: E402

KEEP = ("success", "clean_fail", "unparsed")
LETTER = {"success": "S", "clean_fail": "F", "unparsed": "F"}
NAME = {"gsm8k-test": "gsm8k_test", "gsm8k-train": "gsm8k_train", "gsmplus-test": "gsmplus_test"}


def out_name(r: dict) -> str:
    return NAME.get(r["env_name"], r["task"])


def sig(r: dict) -> bytes:
    return hashlib.md5(f"{r.get('temperature')}|{r.get('sampling_seed')}|{r['all_llm_output']}".encode()).digest()[:10]


def is_ref(r: dict) -> bool:
    return r.get("from_ref") in (True, None)


def read(p: Path):
    with p.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                yield r, r.get("sample_class") or classify(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    base = a.dirs[0].parent
    files = sorted(p for d in a.dirs for p in d.rglob("*.jsonl")
                   if not p.name.endswith("_redo_list.jsonl") and a.out.resolve() not in p.resolve().parents)
    rel = {p: str(p.relative_to(base)) for p in files}

    # 1차: 문항별 분류 개수, 파일별 ref (결과, temperature)
    cls_n, seen = defaultdict(Counter), defaultdict(set)
    refs = defaultdict(lambda: defaultdict(list))            # 문항 → 파일 → [(ref 결과, temperature)]
    for p in files:
        for r, cls in read(p):
            key, h = (out_name(r), r["env_seed"]), sig(r)
            if h not in seen[key]:
                seen[key].add(h)
                cls_n[key][cls] += 1
            if is_ref(r) and (cls, r.get("temperature")) not in refs[key][rel[p]]:
                refs[key][rel[p]].append((cls, r.get("temperature")))
    pair = {k for k, c in cls_n.items() if c["success"] and (c["clean_fail"] or c["unparsed"])}
    del seen

    def base_temp(key, src: str, ref_class) -> tuple[float | None, str]:
        here = [t for c, t in refs[key].get(src, []) if ref_class is None or c == ref_class]
        if len(set(here)) == 1:
            return here[0], "same_file"
        top = src.split("/")[0]
        cand = {t for f, lst in refs[key].items() if f != src and f.split("/")[0] == top and "/redo/" not in f for c, t in lst if c == ref_class}
        return (cand.pop(), "same_dir") if len(cand) == 1 else (None, "not_found" if not cand else "ambiguous")

    # 2차: 쌍 있는 문항의 줄을 모은다
    rows, index, how = defaultdict(list), {}, Counter()
    for p in files:
        for r, cls in read(p):
            key = (out_name(r), r["env_seed"])
            if key not in pair or cls not in KEEP:
                continue
            if is_ref(r):
                info = dict(source=rel[p], pair_dir="base", ref_class=None, base_temperature=r.get("temperature"))
            else:
                t, found = base_temp(key, rel[p], r.get("ref_class"))
                how[(key[0], found)] += 1
                info = dict(source=rel[p], pair_dir=f"{LETTER.get(r.get('ref_class'), '?')}2{LETTER[cls]}", ref_class=r.get("ref_class"), base_temperature=t)
            h = (key, sig(r))
            if h in index:
                old = index[h]
                old["source_files"].append(rel[p])
                old["base_info"].append(info)
                continue
            r.update(sample_class=cls, source_files=[rel[p]], pair_dir=info["pair_dir"], base_temperature=info["base_temperature"], base_info=[info])
            index[h] = r
            rows[key[0]].append(r)

    a.out.mkdir(parents=True, exist_ok=True)
    for name, rs in sorted(rows.items()):
        rs.sort(key=lambda r: (r["env_seed"], r["pair_dir"] != "base", r.get("sampling_seed") or 0))
        with (a.out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: 문항 {len({r['env_seed'] for r in rs})}  줄 {len(rs)}  {dict(sorted(Counter(r['sample_class'] for r in rs).items()))}", flush=True)
    print("base temperature 를 찾은 방법 (뽑은 줄, 파일별 출현 기준):", dict(sorted(how.items())))


if __name__ == "__main__":
    main()
