#!/usr/bin/env python
"""status probe 의 입력만 상태 벡터 v_k 에서 변위 벡터로 바꾼 probe (교수님 항목 6 정방향: 실마리가 상태에 있나 이동에 있나).

(a) 확실한 것 / 막힌 것
    확실: 스텝 마지막 토큰 v_k 로 성공·실패가 약하게 갈린다 (predict/output/*_status*_last_token, AUC 0.6–0.85).
    막힘: 그 정보가 "어디에 있나(v_k)" 에만 있는지, "어떻게 움직였나(변위)" 에도 있는지 모른다.
(b) 이 스크립트가 답하는 질문
    변위 벡터만 넣은 선형 probe 가 성공·실패를 얼마나 맞히는가. 같은 test 에피소드의 v_k probe AUC 와 나란히 본다.
(c) 직접 비교 설계
    기존 status probe 와 입력만 다르다. 분류기는 쌍마다 하나, 그 쌍의 변위만 넣고 양성 = 성공 에피소드, 음성 = 실패 에피소드
    (이진 분류. one-vs-rest 가 아니다 — 양성·음성이 같은 쌍에서 온다).

입력 종류 (--kinds)
    adjacent   v_{k+1} − v_k      k = 1..S−1      target 이름 S{k}→S{k+1}
    from1      v_k − v_1          k = 2..S        target 이름 S1→S{k}       (S1→S2 는 adjacent 와 같은 벡터라 한 번만 학습해 두 곳에 적는다;
                                                                             마지막 쌍 S1→S{T} 는 T 가 같은 에피소드에서 순변위 D)
    state      v_k                k = 1..S        target 이름 S{k}          재현 검사용. 같은 코드·같은 분할로 기존 run 의 AUC 가 다시 나오는지 본다.
    v_k = 스텝 k 마지막 토큰(q=100) 벡터 (latent/pct_vectors 캐시, common.load_last_vectors). answer 구간은 쓰지 않는다.
    GSM 처럼 스텝 수가 다른 데이터셋은 기존 probe 처럼 그 쌍의 두 스텝이 다 있는 에피소드만 쓴다.

기존 run 과 맞춘 것 (REF_RUN = predict/output/<dataset 기본 status run>)
    분할: REF_RUN/test_pred.parquet 에서 seed 마다 test 에피소드 집합을 읽어 그대로 쓴다 (--shared-split 으로 만든 run 이라 seed 당 집합 하나).
          train = 그 seed 의 test 에 없는 나머지 에피소드. 에피소드 키는 4토큰 "<task>/<level>/<status>/<seed>".
    학습: probing.GpuProbe / fit_cpu 를 그대로 import — StandardScaler + L2 로지스틱(C=1, class_weight=balanced), test 는 원 비율.
    seed: REF_RUN 에 있는 seed 전부 (42 123 456 789 1011).
    재현 검사: state 의 스텝별 평균 test AUC 가 REF_RUN/summary.json 과 CHECK_TOL(0.005) 안, test 행 수가 같아야 한다. 아니면 멈춘다
               (벡터나 분할이 다르다는 뜻이라 변위 probe 와의 비교가 성립하지 않는다). --no-check 로 끈다.

읽을 때 주의
    v_{k+1} − v_k 는 [v_k, v_{k+1}] 의 선형 결합이라, 변위 probe 가 상태 probe 보다 낮다고 "이동에 정보가 없다" 는 뜻은 아니다.
    "변위만으로 상태 probe 의 얼마를 회복하나" 로 읽는다.

산출물 (--output, 기본 predict/output/<dataset>_status_delta_last_token/)   ※ summary.json 이 있으면 --force 없이는 중단
    results_all.json   (kind, target, i, j, seed) 마다 n_train, n_test, n_pos_test, train_*/test_* (auc, acc, f1, acc_pos, acc_neg)
    summary.json       {kind: {target: {test_auc{mean,std}, …, n_seeds, n_success_ep, n_failure_ep}}}
    test_pred.parquet  test 행: probe("status"), kind, target, seed, episode, status, y, p
    classifiers/       <kind>_<target>_seed<seed>.pkl (sklearn Pipeline; 방향 비교용)
    meta.json          입력 캐시, REF_RUN, seed, 재현 검사 결과, created, elapsed_s
    그림 predict/figures/<dataset>/status_delta.png / .csv
        x = 스텝. state 는 스텝 k, adjacent 는 도착 스텝 k+1, from1 은 도착 스텝 k 자리에 찍는다. y = test AUC (seed 평균, 오차막대 = seed 간 std ddof=1).
        state 선은 이 스크립트가 다시 학습한 값 (재현 검사를 통과했으므로 REF_RUN 과 같다).
    기존 status 그림(predict/plot.py) 과 같은 지표·같은 색 (성공 빨강 / 실패 남색), 패널 = 입력 종류:
        status_delta_acc.png            P(success) ≥ 0.5 판정 정확도, 성공 행 / 실패 행 따로 (기존 status.png 의 last token 점선과 같은 양)
        status_delta_success_rate.png   P(success) 평균, 성공 / 실패 test 에피소드 따로 (기존 success_rate.png 와 같은 양)
        status_delta_split.csv          위 두 그림의 값 (kind, target, group, acc, acc_err, p_mean, ci95, n)
    --plot-only 는 학습 없이 저장된 test_pred.parquet 로 그림만 다시 만든다.

Usage (레포 루트, cot_llm313)
    python predict/probe_delta_v.py --dataset plan decompose --device cuda:0
    python predict/probe_delta_v.py --dataset gsmplus gsm8k --device cuda:2
    python predict/probe_delta_v.py --dataset plan --device cuda:0 --force
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "metric"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import COLOR, DATASET_NAME, PCT_VECTORS, load_last_vectors, strip_answer, step_mask   # noqa: E402
from probing import GpuProbe, fit_cpu, evaluate, episode_counts                              # noqa: E402

RUNS, FIGURES = ROOT / "predict" / "output", ROOT / "predict" / "figures"
CACHES = {"plan": ["plan/CustomBabyAI-GoToRedBall-Small-4Dists-v0"], "decompose": ["decompose/BabyAI-GoTo-v0"],
          "gsmplus": ["gsmplus/gsmplus-test"], "gsm8k": ["gsm8k/gsm8k-test", "gsm8k/gsm8k-train"]}
REF_RUN = {"plan": "plan_status_notitle_last_token", "decompose": "decompose_status_notitle_last_token",
           "gsm8k": "gsm8k_status_last_token", "gsmplus": "gsmplus_status_last_token"}
KINDS = ("state", "adjacent", "from1")
KIND_STYLE = {"state": ("0.35", "o", "state  v_k"), "adjacent": ("tab:green", "s", "adjacent  v_k − v_{k−1}"),
              "from1": ("tab:orange", "^", "from1  v_k − v_1")}      # 빨강·남색은 성공/실패 전용이라 쓰지 않는다
METRICS = ("test_auc", "test_acc", "test_f1", "test_acc_pos", "test_acc_neg")
CHECK_TOL = 0.005


def pairs_of(kind: str, S: int) -> list[tuple[int, int]]:
    """0-based (i, j). state 는 (k, k)."""
    if kind == "state":
        return [(k, k) for k in range(S)]
    if kind == "adjacent":
        return [(k, k + 1) for k in range(S - 1)]
    return [(0, j) for j in range(1, S)]


def target_name(i: int, j: int) -> str:
    return f"S{i + 1}" if i == j else f"S{i + 1}→S{j + 1}"


def ref_tests(run: Path) -> dict[int, set[str]]:
    """REF_RUN 의 seed 별 test 에피소드 집합 (shared split 이라 타깃을 합쳐도 seed 당 하나)."""
    df = pd.read_parquet(run / "test_pred.parquet", columns=["seed", "episode"])
    df["episode"] = df["episode"].astype(str)
    return {int(s): set(g["episode"].unique()) for s, g in df.groupby("seed")}


def fit_pair(Xp, y, eps, tests, device) -> tuple[list[dict], list[pd.DataFrame], dict]:
    """쌍 하나: seed 마다 REF test 집합으로 나눠 학습·평가. 반환 (seed 별 지표 행, test 예측, {seed: clf})."""
    gpu = GpuProbe(Xp, device) if device != "cpu" else None
    rows, preds, clfs = [], [], {}
    for s, te_set in tests.items():
        m_te = np.fromiter((e in te_set for e in eps), bool, len(eps))
        tr, te = np.flatnonzero(~m_te), np.flatnonzero(m_te)
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            print(f"    [skip] seed={s}: 한 클래스만")
            continue
        if gpu is not None:
            gpu.fit(tr, y[tr], scale=True)
            p, clf = gpu.proba_all(), gpu.to_sklearn()
        else:
            clf, _ = fit_cpu(Xp[tr], y[tr], s, False, True)
            p = clf.predict_proba(Xp)[:, 1]
        m_tr, m_te_ = evaluate(p[tr], y[tr]), evaluate(p[te], y[te])
        rows.append(dict(seed=s, n_train=int(len(tr)), n_test=int(len(te)), n_pos_test=int(y[te].sum()),
                         **{f"train_{k}": float(v) for k, v in m_tr.items()},
                         **{f"test_{k}": float(v) for k, v in m_te_.items()}))
        preds.append(pd.DataFrame(dict(seed=np.int32(s), episode=eps[te], status=y[te].astype(np.int8),
                                       y=y[te].astype(np.int8), p=p[te].astype(np.float64))))
        clfs[s] = clf
    del gpu
    return rows, preds, clfs


def agg(rows: list[dict]) -> dict:
    return {k: dict(mean=float(np.mean([r[k] for r in rows])), std=float(np.std([r[k] for r in rows])))
            for k in METRICS} | {"n_seeds": len(rows)}


def draw(summary: dict, S: int, dataset: str, path: Path) -> pd.DataFrame:
    """x = 도착 스텝. CSV 로도 같은 값을 남긴다 (err = seed 간 std, ddof=1 은 results 에서 다시 계산)."""
    recs = []
    fig, ax = plt.subplots(figsize=(1.3 * S + 2.2, 3.8))
    for kind, (color, marker, lab) in KIND_STYLE.items():
        if kind not in summary:
            continue
        xs, ys, es = [], [], []
        for (i, j) in pairs_of(kind, S):
            t = target_name(i, j)
            if t not in summary[kind]:
                continue
            v = summary[kind][t]
            xs.append(j + 1); ys.append(v["test_auc"]["mean"]); es.append(v["err"])
            recs.append(dict(dataset=dataset, kind=kind, target=t, step=j + 1, auc=v["test_auc"]["mean"], err=v["err"],
                             n_seeds=v["n_seeds"], n_success_ep=v["n_success_ep"], n_failure_ep=v["n_failure_ep"]))
        ax.errorbar(xs, ys, yerr=es, color=color, marker=marker, ms=5, lw=1.5, capsize=3, label=lab)
    ax.axhline(0.5, color="0.6", lw=0.8, ls="--")
    ax.set_xticks(range(1, S + 1)); ax.set_xticklabels([f"S{k}" for k in range(1, S + 1)])
    ax.set_xlabel("step k (displacement probes: arrival step)"); ax.set_ylabel("test AUC (success vs failure)")
    ax.set_title(f"{DATASET_NAME[dataset]} · status probe, input = state vs displacement", fontsize=10)
    ax.grid(axis="y", alpha=0.25); ax.spines[["top", "right"]].set_visible(False); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return pd.DataFrame(recs)


def split_metrics(pred: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """기존 status 그림(predict/plot.py) 과 같은 두 지표를 kind × target × 성공/실패 로.
    acc     P(success) ≥ 0.5 판정 정확도 — seed 마다 계산해 seed 평균, acc_err = seed 간 std (ddof=1)   (plot.metric_status)
    p_mean  P(success) — 에피소드별 seed 평균 뒤 에피소드 평균, ci95 = 에피소드 간 95 % CI                 (plot.metric_success_rate)"""
    d = pred.assign(kind=pred["kind"].astype(str), target=pred["target"].astype(str), episode=pred["episode"].astype(str))
    d["ok"] = (d["p"] >= 0.5).astype(int) == d["y"]
    acc = d.groupby(["kind", "target", "status", "seed"])["ok"].mean().groupby(["kind", "target", "status"]).agg(
        acc="mean", acc_err=lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else 0.0)
    ep = d.groupby(["kind", "target", "status", "episode"])["p"].mean()
    pm = ep.groupby(["kind", "target", "status"]).agg(
        p_mean="mean", ci95=lambda x: float(1.96 * np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0, n="size")
    out = acc.join(pm).reset_index()
    out["group"] = np.where(out["status"] == 1, "success", "failure")
    out["step"] = out["target"].str.extract(r"S(\d+)$").astype(int)                # 도착 스텝
    out.insert(0, "dataset", dataset)
    return out.drop(columns="status").sort_values(["kind", "step", "group"]).reset_index(drop=True)


def draw_split(sm: pd.DataFrame, dataset: str, col: str, err: str, ylabel: str, path: Path):
    """기존 status 그림과 같은 읽기: 빨강 = 성공 에피소드, 남색 = 실패 에피소드. 패널 = 입력 종류, x = 스텝/쌍."""
    kinds = [k for k in KINDS if k in set(sm["kind"])]
    S = int(sm["step"].max())
    fig, axes = plt.subplots(1, len(kinds), figsize=(1.05 * S * len(kinds) + 1.6, 3.4), sharey=True)
    for ax, kind in zip(np.atleast_1d(axes), kinds):
        for g in ("success", "failure"):
            d = sm[(sm["kind"] == kind) & (sm["group"] == g)].sort_values("step")
            ax.errorbar(d["step"], d[col], yerr=d[err], color=COLOR[g], marker="o", ms=5, lw=2, capsize=3, label=g)
        d = sm[(sm["kind"] == kind) & (sm["group"] == "success")].sort_values("step")
        ax.set_xticks(d["step"]); ax.set_xticklabels(d["target"], fontsize=8, rotation=30 if kind != "state" else 0)
        ax.set_xlim(0.6, S + 0.4); ax.set_ylim(-0.03, 1.03)
        ax.axhline(0.5, color="gray", ls=":", lw=1.2)
        ax.set_title(KIND_STYLE[kind][2], fontsize=10)
        ax.grid(axis="y", alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel(ylabel); np.atleast_1d(axes)[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"{DATASET_NAME[dataset]} · status probe (last token), by input", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def draw_all(pred: pd.DataFrame, summary: dict, S: int, dataset: str, fig_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)
    draw(summary, S, dataset, fig_dir / "status_delta.png").to_csv(fig_dir / "status_delta.csv", index=False)
    sm = split_metrics(pred, dataset)
    sm.to_csv(fig_dir / "status_delta_split.csv", index=False)
    draw_split(sm, dataset, "acc", "acc_err", "accuracy", fig_dir / "status_delta_acc.png")
    draw_split(sm, dataset, "p_mean", "ci95", "P(success), last token", fig_dir / "status_delta_success_rate.png")


def run_dataset(dataset: str, a) -> None:
    t0 = time.time()
    out = (a.output / f"{dataset}_status_delta_last_token") if a.output else RUNS / f"{dataset}_status_delta_last_token"
    fig_dir = (a.output / "figures" / dataset) if a.output else FIGURES / dataset
    if a.plot_only:                                                   # 학습 없이 저장된 예측으로 그림만 다시
        draw_all(pd.read_parquet(out / "test_pred.parquet"), json.load(open(out / "summary.json")),
                 json.load(open(out / "meta.json"))["S"], dataset, fig_dir)
        print(f"[{dataset}] figures → {fig_dir}/status_delta{{,_acc,_success_rate}}.png")
        return
    if (out / "summary.json").exists() and not a.force:
        raise SystemExit(f"{out}/summary.json 가 이미 있다 — --force 로 덮어쓴다")
    ref = RUNS / REF_RUN[dataset]
    tests = ref_tests(ref)
    ref_summary = json.load(open(ref / "summary.json"))
    ref_rows = json.load(open(ref / "results_all.json"))
    if a.seeds:
        tests = {s: tests[s] for s in a.seeds}

    X, eps, status, seg_names, _ = load_last_vectors([PCT_VECTORS / c for c in CACHES[dataset]], None)
    X, seg_names = strip_answer(X, seg_names, False)
    X = X.astype(np.float32, copy=False)
    has = step_mask(X); S = X.shape[1]
    eps = np.asarray(eps, dtype=object); status = status.astype(int)
    missing = set().union(*tests.values()) - set(eps.tolist())
    if missing:
        raise SystemExit(f"[{dataset}] REF test 에피소드 {len(missing)}개가 캐시에 없다 (예: {sorted(missing)[:3]})")
    print(f"[{dataset}] {len(eps)} episodes, S={S}, seeds {list(tests)}, REF {ref.name} (test {[len(v) for v in tests.values()]})")

    (out / "classifiers").mkdir(parents=True, exist_ok=True)
    done: dict[tuple[int, int], tuple] = {}                           # (i, j) → 결과 (S1→S2 는 adjacent·from1 이 공유)
    all_rows, pred_frames, summary, check = [], [], {}, {}
    for kind in [k for k in KINDS if k in a.kinds]:                   # state 먼저 (재현 검사)
        summary[kind] = {}
        for (i, j) in pairs_of(kind, S):
            t = target_name(i, j)
            ok = has[:, i] & has[:, j]
            y, e = status[ok], eps[ok]
            n_s, n_f = episode_counts(e, y)
            if min(n_s, n_f) < 2:
                print(f"  [skip] {kind} {t}: 에피소드 부족 (success {n_s} / failure {n_f})")
                continue
            if (i, j) not in done:
                Xp = X[ok, i] if i == j else X[ok, j] - X[ok, i]
                done[(i, j)] = fit_pair(np.ascontiguousarray(Xp), y, e, tests, a.device)
                del Xp
            rows, preds, clfs = done[(i, j)]
            if not rows:
                continue
            all_rows += [dict(kind=kind, target=t, i=i + 1, j=j + 1, **r) for r in rows]
            pred_frames += [p.assign(probe="status", kind=kind, target=t) for p in preds]
            for s, clf in clfs.items():
                pickle.dump(clf, open(out / "classifiers" / f"{kind}_{t.replace('→', '-')}_seed{s}.pkl", "wb"))
            aucs = [r["test_auc"] for r in rows]
            summary[kind][t] = agg(rows) | dict(n_success_ep=n_s, n_failure_ep=n_f,
                                                err=float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0)
            line = f"  {kind:9s} {t:7s} success {n_s:5d} / failure {n_f:5d}  AUC {np.mean(aucs):.3f} ± {np.std(aucs):.3f}"
            if kind == "state":                                       # 재현 검사: 기존 run 의 step_k
                rt = f"step_{i + 1}"
                ref_auc = ref_summary[rt]["test_auc"]["mean"] if not a.seeds else float(np.mean(
                    [r["test_auc"] for r in ref_rows if r["target"] == rt and r["eval_pct"] == "all" and r["seed"] in tests]))
                ref_n = {r["seed"]: r["n_test"] for r in ref_rows if r["target"] == rt and r["eval_pct"] == "all"}
                n_ok = all(ref_n.get(r["seed"]) == r["n_test"] for r in rows)
                check[t] = dict(auc=round(float(np.mean(aucs)), 4), ref=round(ref_auc, 4), n_test_same=bool(n_ok),
                                ok=bool(abs(np.mean(aucs) - ref_auc) <= CHECK_TOL and n_ok))
                line += f"   (REF {ref_auc:.3f}, n_test same {n_ok}) {'OK' if check[t]['ok'] else 'DIFF'}"
            print(line)
        if kind == "state" and not a.no_check and not all(v["ok"] for v in check.values()):
            raise SystemExit(f"[{dataset}] 기존 status probe 재현 실패 — 멈춘다: {check}")

    json.dump(all_rows, open(out / "results_all.json", "w"), indent=2)
    json.dump(summary, open(out / "summary.json", "w"), indent=2, ensure_ascii=False)
    pred = pd.concat(pred_frames, ignore_index=True)
    for c in ("probe", "kind", "target", "episode"):
        pred[c] = pred[c].astype("category")
    pred.to_parquet(out / "test_pred.parquet", index=False)
    draw_all(pred, summary, S, dataset, fig_dir)
    meta = dict(dataset=dataset, caches=CACHES[dataset], ref_run=str(ref), seeds=list(tests), kinds=list(summary), device=a.device,
                n_episodes=int(len(eps)), S=S, state_check=check, check_tol=CHECK_TOL,
                created=datetime.now().isoformat(timespec="seconds"), elapsed_s=round(time.time() - t0, 1))
    json.dump(meta, open(out / "meta.json", "w"), indent=1, ensure_ascii=False)
    print(f"[{dataset}] saved → {out}/ , {fig_dir}/status_delta.png  {meta['elapsed_s']}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", nargs="+", required=True, choices=list(CACHES))
    ap.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="기본: REF_RUN 의 seed 전부")
    ap.add_argument("--device", default="cpu", help="cpu = sklearn | cuda:N = probing.GpuProbe")
    ap.add_argument("--no-check", action="store_true", help="state 재현 검사에 실패해도 계속한다")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--plot-only", action="store_true", help="학습 없이 저장된 test_pred.parquet 로 그림·csv 만 다시 만든다")
    ap.add_argument("--output", type=Path, default=None, help="산출물 루트 (기본 predict/output; 그림은 predict/figures)")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    for ds in a.dataset:
        run_dataset(ds, a)


if __name__ == "__main__":
    main()
