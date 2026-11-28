#!/usr/bin/env python
"""status probe (성공/실패) 를 같은 벡터·같은 분할에서 분류기만 바꿔 비교한다.

질문: test AUC 가 낮은 이유가 (1) 분류기 용량(선형 → MLP) 인가, (2) 과적합(정규화·차원) 인가, (3) 데이터 수인가.

입력  latent/pct_vectors 캐시의 스텝 마지막 토큰(q=100) 벡터, 마지막 레이어 (common.load_last_vectors). answer 구간 포함.
분할  --split ref: REF_RUN/test_pred.parquet 의 seed 별 test 에피소드 집합 그대로 (probe_delta_v.py 와 같은 방식).
      --split own: 캐시에 있는 에피소드만으로 status stratify 80/20 (캐시가 REF 의 일부뿐일 때).
      train = 나머지. --fracs 로 train 에피소드를 status stratify 해서 일부만 쓴다 (test 는 그대로) → 데이터 수 축.

분류기 (--methods)
    linear        StandardScaler + L2 로지스틱 (C=1, balanced, LBFGS)            = 기존 probing.py (재현 확인용)
    pca128_cv     StandardScaler + PCA(128, train 에만 fit) + L2 로지스틱,
                  C 는 5-fold stratified CV 로 {0.001, 0.01, 0.1, 1, 10, 100} 에서 선택  = Sun et al. correctness predictor 설정
    mlp_256       StandardScaler + [Linear(d,256) ReLU Dropout] + Linear(256,1)
    mlp_1024      은닉 폭만 1024
    mlp_256x2     은닉층 2개 (256, 256)
    MLP 공통: 가중 BCE (balanced), AdamW(lr 1e-3, weight_decay 1e-2), batch 256, dropout 0.1,
              train 의 10 % (status stratify) 를 val 로 떼어 val loss 기준 early stopping (patience 10, 최대 200 epoch).
              test 는 학습·선택에 쓰지 않는다.

산출물 (--output, 기본 predict/output/<dataset>_status_compare/)
    results_all.json  (target, method, frac, seed) 마다 n_train, n_test, n_pos_test, train_auc, val_auc, test_auc,
                      test_acc_pos, test_acc_neg, C (선형), epochs (MLP)
    마지막에 seed 평균 표를 찍는다.

Usage (레포 루트, cot_llm313)
    python predict/probe_compare.py --dataset gsm8k plan decompose gsmplus
    python predict/probe_compare.py --dataset plan --seeds 42 --fracs 1.0 --methods linear mlp_256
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
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "metric"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PCT_VECTORS, load_last_vectors, step_mask      # noqa: E402
from probing import GpuProbe, evaluate, episode_counts             # noqa: E402
from probe_delta_v import CACHES, REF_RUN, RUNS, ref_tests        # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
MLP_HIDDEN = {"mlp_256": (256,), "mlp_1024": (1024,), "mlp_256x2": (256, 256)}
METHODS = ("linear", "pca128_cv", *MLP_HIDDEN)
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
DEVICE = "cpu"                                             # --device 로 바꾼다 (linear · MLP 만; pca128_cv 는 sklearn CPU)


def fit_linear(X, y, tr, te, seed):
    g = GpuProbe(X, DEVICE).fit(tr, y[tr], scale=True)
    p = g.proba_all()
    return p, dict(C=1.0)


def fit_pca_cv(X, y, tr, te, seed):
    lr = LogisticRegressionCV(Cs=C_GRID, cv=StratifiedKFold(5, shuffle=True, random_state=seed), scoring="roc_auc",
                              class_weight="balanced", max_iter=2000, n_jobs=-1)
    clf = make_pipeline(StandardScaler(), PCA(n_components=min(128, len(tr) - 1), random_state=42), lr).fit(X[tr], y[tr])
    return clf.predict_proba(X)[:, 1], dict(C=float(lr.C_[0]))


def fit_mlp(hidden):
    def f(X, y, tr, te, seed, lr=1e-3, wd=1e-2, bs=256, drop=0.1, patience=10, max_epochs=200):
        torch.manual_seed(seed)
        fit_i, val_i = train_test_split(tr, test_size=0.1, random_state=seed, stratify=y[tr])
        Xt = torch.from_numpy(X).to(DEVICE)
        mu, sd = Xt[fit_i].mean(0), Xt[fit_i].std(0)
        sd = torch.where(sd > 0, sd, torch.ones_like(sd))
        Z = (Xt - mu) / sd
        yt = torch.from_numpy(y.astype(np.float32)).to(DEVICE)
        n_pos = float(y[fit_i].sum()); n = len(fit_i)
        w_pos, w_neg = n / (2 * n_pos), n / (2 * (n - n_pos))            # balanced
        layers, d = [], X.shape[1]
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(drop)]
            d = h
        net = nn.Sequential(*layers, nn.Linear(d, 1)).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)

        def wloss(idx):
            z = net(Z[idx]).squeeze(1)
            w = torch.where(yt[idx] > 0.5, w_pos, w_neg)
            return (w * nn.functional.binary_cross_entropy_with_logits(z, yt[idx], reduction="none")).mean()

        best, best_state, bad, ep_best = float("inf"), None, 0, 0
        gen = torch.Generator().manual_seed(seed)
        fit_t, val_t = torch.as_tensor(fit_i), torch.as_tensor(val_i, device=DEVICE)
        for ep in range(1, max_epochs + 1):
            net.train()
            perm = fit_t[torch.randperm(len(fit_t), generator=gen)].to(DEVICE)
            for i in range(0, len(perm), bs):
                opt.zero_grad(); wloss(perm[i:i + bs]).backward(); opt.step()
            net.eval()
            with torch.no_grad():
                v = float(wloss(val_t))
            if v < best - 1e-5:
                best, bad, ep_best = v, 0, ep
                best_state = {k: t.clone() for k, t in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        net.load_state_dict(best_state); net.eval()
        with torch.no_grad():
            p = torch.sigmoid(net(Z).squeeze(1)).cpu().numpy()
        return p, dict(epochs=ep_best, val_auc=float(roc_auc_score(y[val_i], p[val_i])), n_fit=len(fit_i))
    return f


FIT = {"linear": fit_linear, "pca128_cv": fit_pca_cv, **{k: fit_mlp(h) for k, h in MLP_HIDDEN.items()}}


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
                          f"{ {k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in extra.items()} } {r['sec']}s")
                    json.dump(rows, open(out / "results_all.json", "w"), indent=1)
    return rows


def table(rows: list[dict]):
    g = defaultdict(list)
    for r in rows:
        g[(r["dataset"], r["target"], r["frac"], r["method"])].append(r)
    print(f"\n{'dataset':10s} {'target':7s} {'frac':>5s} {'method':10s} {'n_tr':>6s} {'n_te':>6s} {'te_fail':>7s} "
          f"{'trAUC':>6s} {'valAUC':>6s} {'teAUC':>6s} {'±':>5s} {'te+':>5s} {'te-':>5s} {'C/epochs':>9s} {'seeds':>5s}")
    for (ds, t, frac, m), rs in g.items():
        mean = lambda k: float(np.mean([r[k] for r in rs])) if all(k in r for r in rs) else float("nan")
        ce = ",".join(str(r.get("C", r.get("epochs"))) for r in rs)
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
    ap.add_argument("--frac-methods", nargs="+", default=["linear", "pca128_cv", "mlp_256"], choices=METHODS,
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
    ap.add_argument("--device", default="cpu", help="cpu | cuda:N — linear(LBFGS) 와 MLP 학습 장치. pca128_cv 는 항상 sklearn CPU")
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
