"""metric/ 공통: 레포 경로, 데이터셋 상수, pct_vectors 캐시 로더, 검정 헬퍼, 층화·셔플·seed 헬퍼.

하위 폴더(pointwise/, transition/) 스크립트는 상단에
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
를 넣고 `from common import ...` 로 가져온다 (직접 실행 관행 유지).

산출물 루트 — 트랙별로 그 트랙 폴더 아래 (환경변수로 바꿀 수 있다 — 검증 실행 때 기존 산출물을 덮어쓰지 않기 위해)
    OUT               = $METRIC_OUT               또는 metric/pointwise/figures          (pointwise 그림 + csv, <dataset>/ 아래)
    OUTPUT            = $METRIC_OUTPUT            또는 metric/pointwise/output           (distance_test 같은 수치 산출물)
    TRANSITION_OUT    = $METRIC_TRANSITION_OUT    또는 metric/transition/figures         (transition 그림 + csv + npz)
    TRANSITION_OUTPUT = $METRIC_TRANSITION_OUTPUT 또는 metric/transition/output    (transition 표·검정 수치)

캐시 경로는 cache_dir() 하나로 조립한다 (variant 단계 추가 대비). 지금 캐시에는 variant 구분이 없어
"original" 외 값은 NotImplementedError.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

# ---------------------------------------------------------------- 경로

ROOT = Path(__file__).resolve().parents[1]                     # 레포 루트 (metric/ 의 부모)
OUT = Path(os.environ.get("METRIC_OUT", ROOT / "metric" / "pointwise" / "figures"))
OUTPUT = Path(os.environ.get("METRIC_OUTPUT", ROOT / "metric" / "pointwise" / "output"))
TRANSITION_OUT = Path(os.environ.get("METRIC_TRANSITION_OUT", ROOT / "metric" / "transition" / "figures"))
TRANSITION_OUTPUT = Path(os.environ.get("METRIC_TRANSITION_OUTPUT", ROOT / "metric" / "transition" / "output"))
PCT_VECTORS = ROOT / "latent" / "pct_vectors"                  # inference/pct_cache.py 출력 루트

# ---------------------------------------------------------------- 상수

STATUSES = ("success", "failure")
Q_LAST = 100                                                   # 구간 마지막 토큰 = q 100 %
COLOR = {"success": "tab:red", "failure": "navy"}              # 고정: success=빨강, failure=진파랑
DATASET_NAME = {"plan": "BabyAI Plan", "decompose": "BabyAI Decompose", "gsm8k": "GSM8K", "gsmplus": "GSM-Plus"}
SIG_P, SIG_R = 0.05, 0.1                                       # 유의 기준: p(two-sided) < 0.05 and |rank-biserial| ≥ 0.1

VARIANTS = ("original",)                                       # 캐시 variant. 지금은 original 뿐.


# ---------------------------------------------------------------- 캐시 경로 조립

def _check_variant(variant: str):
    if variant not in VARIANTS:
        raise NotImplementedError(f"variant={variant!r}: 지금 pct_vectors 캐시에는 variant 구분이 없다 ({VARIANTS})")


def cache_dir(task: str, level: str, variant: str = "original", root: Path = PCT_VECTORS) -> Path:
    """latent/pct_vectors/<task>/<level>. variant 는 지금 "original" 만."""
    _check_variant(variant)
    return root / task / level


def tag_dir(status_dir: Path, tag: str | None) -> Path:
    """<cache>/<status>/<tag>. tag 가 None 이면 chunk_*.pt 가 든 폴더가 하나뿐일 때 그것."""
    if tag:
        return status_dir / tag
    cands = sorted(d for d in status_dir.iterdir() if d.is_dir() and any(d.glob("chunk_*.pt")))
    if len(cands) != 1:
        raise SystemExit(f"{status_dir}: 태그 폴더가 {len(cands)}개 — --tag 로 지정: {[c.name for c in cands]}")
    return cands[0]


# ---------------------------------------------------------------- 로더 (구 distance.py / distance_bar.py / distance_test.py / probe_proj.py)

def load_last_vectors(cache_dirs: list[Path], tag: str | None, variant: str = "original"):
    """(X: (n_ep, n_seg, d) float32 — 빈 구간은 NaN, episodes: list[str], status: (n_ep,) int, seg_names,
        n_steps: (n_ep,) int — 에피소드의 실제 스텝 수 (seg_len > 0 인 스텝 칸, answer 제외))"""
    _check_variant(variant)
    Xs, eps, sts, seg_names, nss = [], [], [], None, []
    for cdir in cache_dirs:
        task, level = cdir.parent.name, cdir.name              # latent/pct_vectors/<task>/<level>
        for status in STATUSES:
            for f in sorted(tag_dir(cdir / status, tag).glob("chunk_*.pt")):
                d = torch.load(f, map_location="cpu", weights_only=False)
                qi = list(d["pct"]).index(Q_LAST)
                V = d["V"][:, :, qi].float()                    # (n_ep, n_seg, d)
                if seg_names is None:
                    seg_names = list(d["seg_names"])
                elif list(d["seg_names"]) != seg_names:
                    raise SystemExit(f"{f}: seg_names 가 다르다 {d['seg_names']} vs {seg_names}")
                Xs.append(V)
                L = d["seg_len"]
                nss.append((L[:, :-1] if list(d["seg_names"])[-1] == "answer" else L) .gt(0).sum(1))
                eps += [f"{task}/{level}/{status}/{s}" for s in d["seeds"]]
                sts += [1 if status == "success" else 0] * len(d["seeds"])
    X = torch.cat(Xs).numpy()
    print(f"loaded {len(eps)} episodes, segments {seg_names}, "
          f"success {sum(sts)} / failure {len(sts) - sum(sts)}")
    return X, eps, np.array(sts, np.int8), seg_names, torch.cat(nss).numpy()


def load_cache_adjacent(cache_dirs: list[Path], tag: str | None):
    """(구 distance_bar.load_cache) pct_vectors 캐시(여러 폴더 가능) → {"cos","euclid"}: (n_ep, S−1) 인접 전이 거리,
    key ["level/status/seed"], steps. 빈 step(NaN) 이 낀 전이는 NaN 으로 전파된다."""
    X, eps, _, seg_names, _ = load_last_vectors(cache_dirs, tag)
    keep = [i for i, s in enumerate(seg_names) if s != "answer"]
    X = X[:, keep].astype(np.float64)
    steps = [seg_names[i] for i in keep]
    A, B = X[:, :-1], X[:, 1:]
    cos = 1.0 - np.einsum("eid,eid->ei", A, B) / (np.linalg.norm(A, axis=-1) * np.linalg.norm(B, axis=-1))
    euc = np.linalg.norm(A - B, axis=-1)
    key = ["/".join(e.split("/")[-3:]) for e in eps]
    return {"cos": cos, "euclid": euc}, key, steps


def load_cache_matrix(cache_dirs: list[Path], tag: str | None):
    """(구 distance_test.load_cache) pairs.npz 없이 pct_vectors 캐시에서 바로: step 마지막 토큰(q=100) 벡터로 cos 거리 행렬.
    반환 M (n_ep, S, S), N (n_ep,) 유효 step 수, key "level/status/seed", steps."""
    X, eps, _, seg_names, n_steps = load_last_vectors(cache_dirs, tag)
    keep = [i for i, s in enumerate(seg_names) if s != "answer"]
    X = X[:, keep].astype(np.float64)
    steps = [seg_names[i] for i in keep]
    Xn = X / np.linalg.norm(X, axis=-1, keepdims=True)
    M = 1.0 - np.einsum("eid,ejd->eij", Xn, Xn)                                  # cos 거리; 빈 step 은 NaN 전파
    N = np.minimum(n_steps, len(steps)).astype(int)
    key = ["/".join(e.split("/")[-3:]) for e in eps]
    return M, N, key, steps


def load_cache_with_prompt(cache_dirs: list[Path], tag: str | None):
    """(구 probe_proj.load_cache) (X: (n_ep, n_seg, d) float32, 빈 구간 NaN | P: (n_ep, d) prompt 마지막 토큰 또는 None
    | episodes | status | seg_names)"""
    Xs, Ps, eps, sts, seg_names = [], [], [], [], None
    for cdir in cache_dirs:
        task, level = cdir.parent.name, cdir.name
        for status in ("success", "failure"):
            sdir = cdir / status
            cands = [sdir / tag] if tag else sorted(d for d in sdir.iterdir() if d.is_dir() and any(d.glob("chunk_*.pt")))
            if len(cands) != 1:
                raise SystemExit(f"{sdir}: 태그 폴더가 {len(cands)}개 — --tag 로 지정")
            for f in sorted(cands[0].glob("chunk_*.pt")):
                d = torch.load(f, map_location="cpu", weights_only=False)
                qi = list(d["pct"]).index(Q_LAST)
                Xs.append(d["V"][:, :, qi].float())
                Ps.append(d["prompt_last"].float() if "prompt_last" in d else None)
                if seg_names is None:
                    seg_names = list(d["seg_names"])
                eps += [f"{task}/{level}/{status}/{s}" for s in d["seeds"]]
                sts += [1 if status == "success" else 0] * len(d["seeds"])
    X = torch.cat(Xs).numpy()
    P = torch.cat(Ps).numpy() if all(p is not None for p in Ps) else None
    print(f"loaded {len(eps)} episodes, segments {seg_names}, success {sum(sts)} / failure {len(sts) - sum(sts)}"
          + ("" if P is None else ", prompt_last 있음"))
    return X, P, eps, np.array(sts, np.int8), seg_names


def load_pred(path: Path, steps: list[str]):
    """(구 distance_test.load_pred) "level/status/seed" → P_t 배열 (S,). target 이 step_k 인 행만, seed 평균."""
    df = pd.read_parquet(path)
    for c in ("probe", "target", "episode"):                          # categorical 이면 .str 가 깨진다
        df[c] = df[c].astype(str)
    df = df[(df["probe"] == "status") & (df["target"].str.startswith("step_"))]
    df = df.assign(ep=df["episode"].str.split("/").str[-3:].str.join("/"),
                   t=df["target"].str.split("_").str[1].astype(int))
    agg = df.groupby(["ep", "t"])["p"].mean().reset_index()
    out = {}
    S = len(steps)
    for ep, g in agg.groupby("ep"):
        P = np.full(S, np.nan)
        P[g["t"].values - 1] = g["p"].values
        out[ep] = P
    return out


# ---------------------------------------------------------------- 검정 (구 distance_test.py)

def cohen_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / s) if s > 0 else float("nan")


def mwu(f, s):
    """failure f vs success s, Mann–Whitney U. r > 0 이면 failure 쪽이 크다."""
    f, s = np.asarray(f, float), np.asarray(s, float)
    f, s = f[~np.isnan(f)], s[~np.isnan(s)]
    if len(f) < 3 or len(s) < 3:
        return None
    r = stats.mannwhitneyu(f, s, alternative="greater")
    r2 = stats.mannwhitneyu(f, s, alternative="two-sided")
    auc = float(r.statistic / (len(f) * len(s)))
    return {"n_f": int(len(f)), "n_s": int(len(s)), "mean_f": float(f.mean()), "mean_s": float(s.mean()),
            "median_f": float(np.median(f)), "median_s": float(np.median(s)),
            "U": float(r.statistic), "p": float(r.pvalue), "p_two_sided": float(r2.pvalue),
            "auc_f_gt_s": auc, "rank_biserial": 2 * auc - 1, "cohen_d": cohen_d(f, s),
            "sig": bool(r2.pvalue < SIG_P and abs(2 * auc - 1) >= SIG_R)}


# ---------------------------------------------------------------- 층화 · 셔플 · seed (transition/ 용, 2026-11-09 추가)

def set_seed(seed: int) -> np.random.Generator:
    """random / numpy / torch 전역 seed 를 고정하고, 지역 난수용 Generator 를 돌려준다."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return np.random.default_rng(seed)


def stratify_by_T(episodes, T) -> dict[int, np.ndarray]:
    """스텝 수 T 별 층화. episodes 와 같은 길이의 T (에피소드별 스텝 수) 를 받아 {T: 에피소드 인덱스 배열} 을 돌려준다.
    인덱스는 episodes 순서 기준 (load_last_vectors 의 n_steps 를 그대로 넣으면 된다)."""
    T = np.asarray(T)
    if len(T) != len(episodes):
        raise ValueError(f"episodes {len(episodes)} 개, T {len(T)} 개 — 길이가 다르다")
    return {int(t): np.flatnonzero(T == t) for t in np.unique(T)}


def shuffle_step_order(vectors: np.ndarray, seed: int) -> np.ndarray:
    """에피소드 안에서 스텝 순서를 섞은 baseline. vectors (n_ep, n_seg, d); 빈 스텝(NaN 칸) 은 자리를 지키고
    유효한 스텝끼리만 섞는다. 원본은 건드리지 않고 복사본을 돌려준다."""
    rng = np.random.default_rng(seed)
    out = vectors.copy()
    valid = ~np.isnan(vectors).any(-1)                             # (n_ep, n_seg)
    for i in range(vectors.shape[0]):
        idx = np.flatnonzero(valid[i])
        if len(idx) > 1:
            out[i, idx] = vectors[i, rng.permutation(idx)]
    return out


# ---------------------------------------------------------------- 스텝 구조 (2026-11-09, 구 pca_delta_v.compute 에서 옮김; transition/ 공용)

def strip_answer(X: np.ndarray, seg_names: list[str], with_answer: bool = False):
    """answer(터미널) 구간을 기본으로 뺀다. X (n_ep, n_seg, …) 의 두 번째 축과 seg_names 를 함께 자른다."""
    if not with_answer and seg_names and seg_names[-1] == "answer":
        return X[:, :-1], list(seg_names[:-1])
    return X, list(seg_names)


def step_mask(X: np.ndarray) -> np.ndarray:
    """(n_ep, n_seg) bool — 그 스텝이 있는지 (pad 캐시의 빈 스텝은 NaN 벡터). X 는 (n_ep, n_seg, d) 또는 (n_ep, n_seg, n_pct, d)."""
    return ~np.isnan(X).reshape(X.shape[0], X.shape[1], -1).any(axis=2)


def n_valid_steps(X: np.ndarray) -> np.ndarray:
    """에피소드별 유효 스텝 수 T (빈 스텝은 항상 뒤쪽이라 개수 = 마지막 유효 index + 1)."""
    return step_mask(X).sum(1)


def make_pairs(n_seg: int) -> list[tuple[int, int]]:
    """i<j 인 모든 (i, j) — 인접과 누적 전부. 0-based."""
    return [(i, j) for i in range(n_seg) for j in range(i + 1, n_seg)]


def pair_valid(has: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray:
    """(n_ep, n_pairs) bool — 쌍 (i, j) 의 두 스텝이 다 있는지."""
    return np.stack([has[:, i] & has[:, j] for i, j in pairs], axis=1)


def test_episodes(pred_path: Path) -> set[str]:
    """test_pred.parquet 의 에피소드 집합. 키는 4토큰 전체 "<task>/<level>/<status>/<seed>" (gsm8k 는 level 이 test/train 으로 갈려 3토큰이면 충돌)."""
    df = pd.read_parquet(pred_path, columns=["episode"])
    return set(df["episode"].astype(str).unique())


def load_pred4(pred_path: Path, steps: list[str]):
    """load_pred 와 같은 P_t 배열을 돌려주되 키를 4토큰 전체 에피소드 id 로 둔다 (table.py 이후 transition/ 용. load_pred 는 pointwise 동결)."""
    df = pd.read_parquet(pred_path)
    for c in ("probe", "target", "episode"):
        df[c] = df[c].astype(str)
    df = df[(df["probe"] == "status") & (df["target"].str.startswith("step_"))]
    df = df.assign(t=df["target"].str.split("_").str[1].astype(int))
    agg = df.groupby(["episode", "t"])["p"].mean().reset_index()
    out, S = {}, len(steps)
    for ep, g in agg.groupby("episode"):
        P = np.full(S, np.nan)
        P[g["t"].values - 1] = g["p"].values
        out[ep] = P
    return out


def iter_q_chunks(cache_dirs: list[Path], tag: str | None, variant: str = "original"):
    """q 그리드 전체 벡터를 청크 단위로 스트리밍한다 (전체 V 는 plan 9.6GB 라 한 번에 안 올린다).
    yield (V (n, n_seg, n_pct, d) float32 — 빈 스텝 NaN, eps list[str], status (n,) int8, pct list[int], seg_names list[str])."""
    _check_variant(variant)
    for cdir in cache_dirs:
        task, level = cdir.parent.name, cdir.name
        for status in STATUSES:
            for f in sorted(tag_dir(cdir / status, tag).glob("chunk_*.pt")):
                d = torch.load(f, map_location="cpu", weights_only=False)
                V = d["V"].float().numpy()
                eps = [f"{task}/{level}/{status}/{s}" for s in d["seeds"]]
                st = np.full(len(eps), 1 if status == "success" else 0, np.int8)
                yield V, eps, st, [int(q) for q in d["pct"]], list(d["seg_names"])
