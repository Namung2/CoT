#!/usr/bin/env python
"""transition/ 항목 6 역방향: 기준 전이(기본 S1→S2) 의 거리가 성공군 정상 범위 밖이면 다 실패인가 — 꼬리 집단의 실패율 lift.
입력은 table.py 의 table_wide.parquet 뿐이다. 캐시를 읽지 않는다.

(a) 확실한 것 / 막힌 것
    확실: 정방향(프로브) 으로 Δv 에서 status 를 일부 맞힌다 (predict/probe_delta_v.py). 막힘: 거꾸로 "거리가 이상하면 실패" 가 얼마나 성립하는지 모른다.
(b) 이 스크립트가 답하는 질문
    성공 에피소드의 euclid_S{k} 분포로 정상 범위를 잡고, 그 밖(짧음 / 김) 에 있는 에피소드의 실패율이 기저 실패율의 몇 배인가 (lift).
(c) 직접 비교 설계
    정상 범위는 성공군에서만 잡지만(정의상), 비교는 꼬리 집단 전체의 실패율 vs 전체 기저 실패율이다. GSM 은 T 층 안에서 같은 계산을 하고 n 가중 평균한다.

정의 (기준 위치 k = --position, 기본 1 → euclid_S1 = S1→S2 전이 거리 d)
    정상 범위   [lo, hi] = 성공 에피소드 d 의 --lo, --hi 분위수 (기본 5 %, 95 %)
    집단        below (d < lo, 짧음) / above (d > hi, 김) / inside (lo ≤ d ≤ hi)
    fail_rate   집단 안 실패 비율,  base_rate = 집단 분할 전 전체 실패 비율,  lift = fail_rate / base_rate
    CI          에피소드 복원추출 부트스트랩 --n-boot (기본 1000) 회. 매 회 성공군 분위수도 다시 잡고(정상 범위도 추정량이므로) 집단·실패율·기저율을 다시 계산해 lift 의 2.5/97.5 % 분위.
    층화        T 층마다 위 계산 (정상 범위도 층 안의 성공군으로). 실패 n < --min-fail (기본 20) 층 제외 (stats.py 규칙), meta.json 에 기록.
                층별 lift 를 층의 에피소드 수 n_T 로 가중 평균 → stratified=1 행. 부트스트랩도 층 안에서 재표집해 가중 평균을 반복.
                비층화(전체 pooled) 값은 stratified=0 행으로 같이 저장한다 (GSM 은 보고용, BabyAI 는 T=5 단일층이라 둘이 같다).
    --shuffle-labels  status 를 전역으로 섞고 같은 절차 → lift ≈ 1 이어야 한다 (점검). 산출물은 reverse/shuffle_check_seed<seed>/, 그림 없음.

산출물 (--out, 기본 metric/transition/output/<dataset>/reverse/)   ※ lift.csv 가 있으면 --force 없이는 중단
    lift.csv    dataset, subset, position, tail(below|above|inside), stratified(0|1), n, n_fail, fail_rate, base_rate, lift, lift_lo, lift_hi, lo, hi, strata_used
                (stratified=1 행의 n·n_fail 은 사용 층 합, lo·hi 는 층별 값의 n 가중 평균 — 표시용)
    meta.json   lo/hi 분위, min_fail, 제외 층(subset 별), 층별 n_s/n_f, n_boot, seed, shuffle_labels, 입력 표, created, elapsed_s
    그림 (metric/transition/figures/<dataset>/)  reverse_S{k}.png : euclid_S{k} 히스토그램 status 별(밀도) + 정상 범위 음영 + 꼬리 실패율·lift 숫자. subset 마다 패널.

Usage (레포 루트, cot_llm313. CPU, 데이터셋당 수십 초)
    python metric/transition/reverse.py --dataset plan decompose gsmplus gsm8k --subset all test
    python metric/transition/reverse.py --dataset plan --position 3 --force          # S3→S4 기준
    python metric/transition/reverse.py --dataset plan gsmplus --shuffle-labels --seed 1
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import TRANSITION_OUT, TRANSITION_OUTPUT, DATASET_NAME, COLOR, set_seed, stratify_by_T   # noqa: E402

TAILS = ("below", "above", "inside")


# ---------------------------------------------------------------- 핵심 계산

def tail_rates(d: np.ndarray, fail: np.ndarray, lo_q: float, hi_q: float):
    """d 거리, fail 0/1. 성공군 분위수로 정상 범위를 잡고 꼬리별 (n, n_fail, fail_rate), base_rate, lo, hi."""
    lo, hi = np.percentile(d[fail == 0], [lo_q, hi_q])
    groups = {"below": d < lo, "above": d > hi, "inside": (d >= lo) & (d <= hi)}
    base = fail.mean()
    out = {}
    for t, m in groups.items():
        n = int(m.sum()); nf = int(fail[m].sum())
        out[t] = (n, nf, nf / n if n else np.nan)
    return out, float(base), float(lo), float(hi)


def lifts(d, fail, lo_q, hi_q) -> dict:
    rates, base, lo, hi = tail_rates(d, fail, lo_q, hi_q)
    return {t: (rates[t][2] / base if base > 0 else np.nan) for t in TAILS}


def boot_lift(d, fail, lo_q, hi_q, n_boot, rng) -> dict:
    """에피소드 복원추출 → lift 재계산 → 2.5/97.5 %."""
    n = len(d); acc = {t: np.full(n_boot, np.nan) for t in TAILS}
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        if fail[i].sum() == 0 or (fail[i] == 0).sum() < 2:
            continue
        L = lifts(d[i], fail[i], lo_q, hi_q)
        for t in TAILS:
            acc[t][b] = L[t]
    return {t: tuple(np.nanpercentile(acc[t], [2.5, 97.5])) for t in TAILS}


def stratified(d, fail, T, lo_q, hi_q, min_fail, n_boot, rng):
    """층별 계산 후 n_T 가중 평균. 반환 (rows dict[tail] → dict, used strata, dropped, per-stratum table)."""
    strata = stratify_by_T(T, T)
    used, dropped, per = {}, {}, {}
    for t, idx in strata.items():
        nf = int(fail[idx].sum()); ns = len(idx) - nf
        if nf < min_fail:
            dropped[t] = f"n_fail={nf}<{min_fail}"
        elif ns < 20:
            dropped[t] = f"n_succ={ns}<20"
        else:
            used[t] = idx
    if not used:
        return None, used, dropped, per
    w = {t: len(i) for t, i in used.items()}; W = sum(w.values())
    point = {t: dict(n=0, n_fail=0, fail_rate=0.0, base_rate=0.0, lift=0.0, lo=0.0, hi=0.0) for t in TAILS}
    for t, idx in used.items():
        rates, base, lo, hi = tail_rates(d[idx], fail[idx], lo_q, hi_q)
        per[int(t)] = dict(n=len(idx), n_fail=int(fail[idx].sum()), base_rate=base, lo=lo, hi=hi,
                           **{f"{k}_lift": (rates[k][2] / base if base > 0 else np.nan) for k in TAILS},
                           **{f"{k}_n": rates[k][0] for k in TAILS})
        for k in TAILS:
            p = point[k]; wt = w[t] / W
            p["n"] += rates[k][0]; p["n_fail"] += rates[k][1]
            p["fail_rate"] += wt * (rates[k][2] if np.isfinite(rates[k][2]) else 0.0)
            p["base_rate"] += wt * base; p["lift"] += wt * (rates[k][2] / base if base > 0 and np.isfinite(rates[k][2]) else 0.0)
            p["lo"] += wt * lo; p["hi"] += wt * hi
    # 부트스트랩: 층 안에서 재표집, 가중 평균 반복
    acc = {k: np.full(n_boot, np.nan) for k in TAILS}
    for b in range(n_boot):
        tot = {k: 0.0 for k in TAILS}; ok = True
        for t, idx in used.items():
            i = idx[rng.integers(0, len(idx), len(idx))]
            if fail[i].sum() == 0 or (fail[i] == 0).sum() < 2:
                ok = False; break
            L = lifts(d[i], fail[i], lo_q, hi_q)
            for k in TAILS:
                tot[k] += w[t] / W * (L[k] if np.isfinite(L[k]) else 0.0)
        if ok:
            for k in TAILS:
                acc[k][b] = tot[k]
    for k in TAILS:
        lo_, hi_ = np.nanpercentile(acc[k], [2.5, 97.5])
        point[k]["lift_lo"], point[k]["lift_hi"] = float(lo_), float(hi_)
    return point, used, dropped, per


# ---------------------------------------------------------------- 그림

def draw(panels: list[tuple[str, np.ndarray, np.ndarray, dict]], path: Path, title: str, xlabel: str):
    fig, axes = plt.subplots(1, len(panels), figsize=(5.0 * len(panels), 3.8), squeeze=False)
    for ax, (subset, d, fail, info) in zip(axes[0], panels):
        bins = np.linspace(np.nanpercentile(d, 0.2), np.nanpercentile(d, 99.8), 60)
        for st, m in (("success", fail == 0), ("failure", fail == 1)):
            ax.hist(d[m], bins=bins, density=True, histtype="step", lw=1.4, color=COLOR[st], label=f"{st} (n={int(m.sum())})")
        ax.axvspan(info["lo"], info["hi"], color="0.5", alpha=0.12, lw=0)
        ax.axvline(info["lo"], color="0.4", lw=0.8, ls="--"); ax.axvline(info["hi"], color="0.4", lw=0.8, ls="--")
        ymax = ax.get_ylim()[1]
        for tail, x, ha in (("below", info["lo"], "right"), ("above", info["hi"], "left")):
            r = info["rows"][tail]
            ax.text(x, ymax * 0.97, f" {tail}\n n={r['n']}\n fail {100 * r['fail_rate']:.1f}%\n lift {r['lift']:.2f}\n [{r['lift_lo']:.2f}, {r['lift_hi']:.2f}] ",
                    ha=ha, va="top", fontsize=7)
        ins = info["rows"]["inside"]
        ax.text((info["lo"] + info["hi"]) / 2, ymax * 0.97, f"inside n={ins['n']}\nfail {100 * ins['fail_rate']:.1f}% (base {100 * ins['base_rate']:.1f}%)\nlift {ins['lift']:.2f}",
                ha="center", va="top", fontsize=7)
        ax.set_title(f"subset={subset}" + ("  (T-stratified lifts)" if info["stratified"] else ""), fontsize=9)
        ax.set_xlabel(xlabel, fontsize=8); ax.set_ylabel("density", fontsize=8); ax.legend(fontsize=7, loc="center right", frameon=False)
        ax.grid(axis="y", alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- main

def run_dataset(dataset: str, a, rng) -> None:
    t0 = time.time()
    tdir = TRANSITION_OUTPUT / dataset
    wide = pd.read_parquet(tdir / "table_wide.parquet")
    col = f"euclid_S{a.position}"
    if col not in wide.columns:
        raise SystemExit(f"{dataset}: {col} 열이 없다 (있는 위치: {[c for c in wide.columns if c.startswith('euclid_S')]})")
    out = (a.out or TRANSITION_OUTPUT) / dataset / "reverse"
    if a.shuffle_labels:
        out = out / f"shuffle_check_seed{a.seed}"
    if (out / "lift.csv").exists() and not a.force:
        raise SystemExit(f"{out}/lift.csv 가 이미 있다 — --force 로 덮어쓴다")
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = (a.out / dataset / "reverse") if a.out else TRANSITION_OUT / dataset
    if a.shuffle_labels:
        wide = wide.assign(status=rng.permutation(wide["status"].to_numpy()))
        print(f"[{dataset}] --shuffle-labels: status 를 전역으로 섞었다")

    rows, meta_sub, panels = [], {}, []
    for subset in a.subset:
        df = wide if subset == "all" else wide[wide.is_test == 1]
        df = df[df[col].notna()].reset_index(drop=True)
        d = df[col].to_numpy(float); fail = (1 - df["status"].to_numpy(int)); T = df["T"].to_numpy(int)
        pos_label = f"S{a.position}→S{a.position + 1}"

        # 비층화 (pooled)
        rates, base, lo, hi = tail_rates(d, fail, a.lo, a.hi)
        ci = boot_lift(d, fail, a.lo, a.hi, a.n_boot, rng)
        pooled = {}
        for t in TAILS:
            n, nf, fr = rates[t]
            pooled[t] = dict(n=n, n_fail=nf, fail_rate=fr, base_rate=base, lift=fr / base, lift_lo=ci[t][0], lift_hi=ci[t][1], lo=lo, hi=hi)
            rows.append(dict(dataset=dataset, subset=subset, position=pos_label, tail=t, stratified=0, **pooled[t], strata_used=""))
        print(f"[{dataset}/{subset}] {pos_label} n={len(d)} base fail {100 * base:.1f}%  normal [{lo:.1f}, {hi:.1f}]  pooled lift: "
              + "  ".join(f"{t} {pooled[t]['lift']:.2f} [{pooled[t]['lift_lo']:.2f},{pooled[t]['lift_hi']:.2f}] (n={pooled[t]['n']})" for t in TAILS))

        # 층화
        point, used, dropped, per = stratified(d, fail, T, a.lo, a.hi, a.min_fail, a.n_boot, rng)
        strata_n = {int(t): {"n_s": int((fail[i] == 0).sum()), "n_f": int(fail[i].sum())} for t, i in stratify_by_T(T, T).items()}
        if point is not None:
            for t in TAILS:
                rows.append(dict(dataset=dataset, subset=subset, position=pos_label, tail=t, stratified=1, **point[t], strata_used=",".join(map(str, used))))
            print(f"  stratified (T {list(used)}; dropped {dropped}): "
                  + "  ".join(f"{t} {point[t]['lift']:.2f} [{point[t]['lift_lo']:.2f},{point[t]['lift_hi']:.2f}]" for t in TAILS))
        meta_sub[subset] = dict(n=len(d), strata=strata_n, dropped={str(k): v for k, v in dropped.items()}, strata_used=[int(t) for t in used],
                                per_stratum={str(k): v for k, v in per.items()})
        info = dict(lo=lo, hi=hi, rows=(point if (point is not None and len(used) > 1) else pooled), stratified=bool(point is not None and len(used) > 1))
        panels.append((subset, d, fail, info))

    pd.DataFrame(rows).to_csv(out / "lift.csv", index=False)
    if not a.shuffle_labels:
        fig_dir.mkdir(parents=True, exist_ok=True)
        draw(panels, fig_dir / f"reverse_S{a.position}.png",
             f"{DATASET_NAME[dataset]} · euclid S{a.position}→S{a.position + 1} · normal range = success [{a.lo:g}%, {a.hi:g}%]  (shaded; pooled range, lifts "
             + ("T-stratified where T varies)" if any(p[3]['stratified'] for p in panels) else "pooled)"), f"‖v_{a.position + 1} − v_{a.position}‖")
    meta = dict(dataset=dataset, position=a.position, column=col, lo_q=a.lo, hi_q=a.hi, min_fail=a.min_fail, n_boot=a.n_boot, seed=a.seed,
                shuffle_labels=a.shuffle_labels, table=str(tdir / "table_wide.parquet"), subsets=meta_sub,
                created=datetime.now().isoformat(timespec="seconds"), elapsed_s=round(time.time() - t0, 1))
    json.dump(meta, open(out / "meta.json", "w"), indent=1, ensure_ascii=False)
    print(f"[{dataset}] saved → {out}/  {meta['elapsed_s']}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", nargs="+", required=True, choices=list(DATASET_NAME))
    ap.add_argument("--position", type=int, default=1, help="기준 전이 k (euclid_S{k} = S{k}→S{k+1}). 기본 1")
    ap.add_argument("--lo", type=float, default=5.0); ap.add_argument("--hi", type=float, default=95.0)
    ap.add_argument("--subset", nargs="+", default=["all"], choices=["all", "test"])
    ap.add_argument("--min-fail", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle-labels", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="산출물 루트 (기본 metric/transition/output; <dataset>/reverse/ 가 붙는다)")
    a = ap.parse_args()
    rng = set_seed(a.seed)
    for ds in a.dataset:
        run_dataset(ds, a, rng)


if __name__ == "__main__":
    main()
