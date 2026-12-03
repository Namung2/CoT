#!/usr/bin/env python
"""status probe (성공/실패): L2 로지스틱의 C 를 train 안에서 골라 쓴다 (sunwoolee probe_exp/status_reg_sweep.py 와 같은 절차).

입력  latent/pct_vectors 캐시의 스텝 마지막 토큰(q=100) 벡터, 마지막 레이어 (common.load_last_vectors). answer 구간 포함.
분할  --split ref: REF_RUN/test_pred.parquet 의 seed 별 test 에피소드 집합 그대로 (probe_delta_v.py 와 같은 방식).
      --split own: 캐시에 있는 에피소드만으로 status stratify 80/20 (캐시가 REF 의 일부뿐일 때).
      train = 나머지. --fracs 로 train 에피소드를 status stratify 해서 일부만 쓴다 (test 는 그대로) → 데이터 수 축.

분류기 (--methods)
    linear_csweep StandardScaler + L2 로지스틱 (balanced, LBFGS) = probing.py 의 GpuProbe.
                  C 를 {1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1} 중 train 의 20 % (status stratify) 검증 AUC 로 고르고
                  train 전체로 다시 학습한다. test 는 선택에 쓰지 않는다.

산출물 (--output, 기본 predict/output/<dataset>_status_compare/)
    results_all.json  (target, method, frac, seed) 마다 n_train, n_test, n_pos_test, train_auc, val_auc, test_auc,
                      test_acc_pos, test_acc_neg, C (고른 값), val_auc_by_C
    마지막에 seed 평균 표를 찍는다.

Usage (레포 루트, cot_llm313)
    python predict/probe_compare.py --dataset gsm8k plan decompose gsmplus --seeds 42 123 456 789 1011 --fracs 1.0
    python predict/probe_compare.py --dataset gsm8k --targets step_4 --seeds 42 --fracs 1.0 --cache-root /dataset/cot/latent/pct_vectors
"""
from __future__ import annotations

import argparse
import warnings
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "metric"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PCT_VECTORS, load_last_vectors, step_mask      # noqa: E402
from probing import GpuProbe, evaluate, episode_counts             # noqa: E402
from probe_delta_v import CACHES, REF_RUN, RUNS, ref_tests        # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
METHODS = ("linear_csweep",)
C_SWEEP = [1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0]   # linear_csweep 용. sunwoolee probe_exp/status_reg_sweep.py 의 C_GRID 와 같다
DEVICE = "cpu"                                             # --device 로 바꾼다


def fit_linear_csweep(X, y, tr, te, seed):
    """StandardScaler + balanced L2 로지스틱에서 C 를 고른다 (sunwoolee probe_exp/status_reg_sweep.py 의 mode=last 와 같은 절차).
    train 에피소드의 20 % 를 status stratify 로 떼어 (random_state=seed) 나머지로 C_SWEEP 의 각 C 를 학습하고,
    검증 AUC 가 가장 높은 C 로 train 전체에 다시 학습한다. test 는 선택에 쓰지 않는다."""
    fit_i, val_i = train_test_split(tr, test_size=0.2, random_state=seed, stratify=y[tr])
    g = GpuProbe(X, DEVICE)
    val = {C: float(roc_auc_score(y[val_i], g.fit(fit_i, y[fit_i], scale=True, C=C).proba_all()[val_i])) for C in C_SWEEP}
    best = max(C_SWEEP, key=lambda C: val[C])
    p = g.fit(tr, y[tr], scale=True, C=best).proba_all()
    return p, dict(C=best, val_auc=val[best], val_auc_by_C={f"{C:g}": round(v, 4) for C, v in val.items()})


FIT = {"linear_csweep": fit_linear_csweep}


def run_dataset(ds: str, a) -> list[dict]:
    out = (a.output or RUNS) / f"{ds}_{a.suffix}"
    out.mkdir(parents=True, exist_ok=True)
    X, eps, status, seg_names, _ = load_last_vectors([(a.cache_root or PCT_VECTORS) / c for c in CACHES[ds]], None)
    X = X.astype(np.float32, copy=False)
    has = step_mask(X)
    eps = np.asarray(eps, dtype=object); status = status.astype(int)
    if a.n_steps is not None:                              # 스텝 수가 정확히 n 인 에피소드만 (answer 구간 제외하고 센다)
        T = has[:, :-1].sum(1) if seg_names[-1] == "answer" else has.sum(1)
        keep = T == a.n_steps
        print(f"[{ds}] --n-steps {a.n_steps}: {int(keep.sum())}/{len(keep)} 에피소드 "
              f"(success {int(status[keep].sum())} / failure {int((1 - status[keep]).sum())}), "
              f"T 분포 {{{', '.join(f'{int(t)}: {int(c)}' for t, c in zip(*np.unique(T, return_counts=True)))}}}")
        X, has, eps, status = X[keep], has[keep], eps[keep], status[keep]
    if a.split == "ref":
        tests = ref_tests(RUNS / REF_RUN[ds])
        tests = {s: tests[s] for s in a.seeds}
        missing = set().union(*tests.values()) - set(eps.tolist())
        if missing and a.n_steps is None:                  # --n-steps 면 test 도 그 에피소드만 남는 게 정상
            raise SystemExit(f"[{ds}] REF test 에피소드 {len(missing)}개가 캐시에 없다 — 캐시가 일부뿐이면 --split own")
    else:                                                  # 캐시에 있는 에피소드만으로 status stratify 80/20
        tests = {s: set(train_test_split(eps, test_size=0.2, random_state=s, stratify=status)[1].tolist()) for s in a.seeds}
    print(f"[{ds}] split={a.split} episodes={len(eps)} d={X.shape[2]} test={[len(v) for v in tests.values()]}")
    rows = []
    for k, seg in enumerate(seg_names):
        t = seg if seg == "answer" else f"step_{k + 1}"
        if a.targets and t not in a.targets:
            continue
        ok = has[:, k]
        Xk, y, e = np.ascontiguousarray(X[ok, k]), status[ok], eps[ok]
        if min(episode_counts(e, y)) < 20:
            print(f"[{ds}] [skip] {t}: 에피소드 부족 {episode_counts(e, y)}")
            continue
        for s, te_set in tests.items():
            m_te = np.fromiter((x in te_set for x in e), bool, len(e))
            tr_all, te = np.flatnonzero(~m_te), np.flatnonzero(m_te)
            if len(np.unique(y[te])) < 2:
                continue
            for frac in a.fracs:
                tr = tr_all if frac >= 1 else train_test_split(tr_all, train_size=frac, random_state=s, stratify=y[tr_all])[0]
                for m in a.methods:
                    if frac < 1 and m not in a.frac_methods:
                        continue
                    t0 = time.time()
                    p, extra = FIT[m](Xk, y, tr, te, s)
                    m_tr, m_te_ = evaluate(p[tr], y[tr]), evaluate(p[te], y[te])
                    r = dict(dataset=ds, target=t, method=m, frac=frac, seed=s, n_train=int(len(tr)),
                             n_train_neg=int((y[tr] == 0).sum()), n_test=int(len(te)), n_pos_test=int(y[te].sum()),
                             train_auc=m_tr["auc"], test_auc=m_te_["auc"], test_acc_pos=m_te_["acc_pos"],
                             test_acc_neg=m_te_["acc_neg"], sec=round(time.time() - t0, 1), **extra)
                    rows.append(r)
                    print(f"[{ds}] {t:7s} seed={s:4d} frac={frac:<4} {m:10s} n_tr={len(tr):6d} "
                          f"trAUC={r['train_auc']:.3f} teAUC={r['test_auc']:.3f} "
                          f"{ {k_: (float(f"{v:.3g}") if isinstance(v, float) else v) for k_, v in extra.items()} } {r['sec']}s")
                    json.dump(rows, open(out / "results_all.json", "w"), indent=1)
    return rows


def table(rows: list[dict]):
    g = defaultdict(list)
    for r in rows:
        g[(r["dataset"], r["target"], r["frac"], r["method"])].append(r)
    print(f"\n{'dataset':10s} {'target':7s} {'frac':>5s} {'method':10s} {'n_tr':>6s} {'n_te':>6s} {'te_fail':>7s} "
          f"{'trAUC':>6s} {'valAUC':>6s} {'teAUC':>6s} {'±':>5s} {'te+':>5s} {'te-':>5s} {'C':>9s} {'seeds':>5s}")
    for (ds, t, frac, m), rs in g.items():
        mean = lambda k: float(np.mean([r[k] for r in rs])) if all(k in r for r in rs) else float("nan")
        ce = ",".join(str(r.get("C")) for r in rs)
        print(f"{ds:10s} {t:7s} {frac:5.2f} {m:10s} {mean('n_train'):6.0f} {mean('n_test'):6.0f} "
              f"{mean('n_test') - mean('n_pos_test'):7.0f} {mean('train_auc'):6.3f} {mean('val_auc'):6.3f} "
              f"{mean('test_auc'):6.3f} {np.std([r['test_auc'] for r in rs]):5.3f} {mean('test_acc_pos'):5.2f} "
              f"{mean('test_acc_neg'):5.2f} {ce:>9s} {len(rs):5d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", nargs="+", required=True, choices=list(CACHES))
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.25, 0.5, 1.0], help="train 에피소드 중 쓰는 비율")
    ap.add_argument("--frac-methods", nargs="+", default=list(METHODS), choices=METHODS,
                    help="frac < 1 에서도 돌리는 분류기 (나머지는 frac 1.0 만)")
    ap.add_argument("--targets", nargs="+", default=None, help="예: step_1 step_4 answer (기본 전부)")
    ap.add_argument("--split", choices=("ref", "own"), default="ref",
                    help="ref: REF_RUN 의 test 에피소드 (캐시가 REF 와 같을 때) | own: 캐시 에피소드를 status stratify 80/20")
    ap.add_argument("--cache-root", type=Path, default=None,
                    help="pct_vectors 루트 (기본 latent/pct_vectors; 전체 캐시는 /dataset/cot/latent/pct_vectors)")
    ap.add_argument("--n-steps", type=int, default=None,
                    help="스텝 수가 정확히 이 값인 에피소드만 쓴다 (train·test 모두; 분할은 그대로)")
    ap.add_argument("--suffix", default="status_compare", help="출력 폴더 이름 <dataset>_<suffix>")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--device", default="cpu", help="cpu | cuda:N — LBFGS 학습 장치")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    global DEVICE
    DEVICE = a.device
    if DEVICE != "cpu" and not torch.cuda.is_available():
        raise SystemExit("CUDA 를 쓸 수 없다 — --device cpu 로")
    rows = []
    for ds in a.dataset:
        rows += run_dataset(ds, a)
    table(rows)


if __name__ == "__main__":
    main()
