#!/usr/bin/env python
"""transition/ 항목 3: 전이 거리를 위치별로 따로 보지 않고 한 혼합모형에 넣어, 위치(+T)·status·위치×status 가 거리 분산을 각각 얼마나 설명하는지 본다.
입력은 table.py 의 table_long.parquet 뿐이다. 캐시를 읽지 않는다.

(a) 확실한 것 / 막힌 것
    확실: 위치별 pooled 비교(KSC 그림 4, stats.py position.csv) 에서 몇 위치는 성공·실패가 갈린다. 층화 요약량(stats.py) 은 GSM 의 L 만 갈린다.
    막힘: 거리 분산 가운데 "위치가 정하는 몫" 과 "status 가 정하는 몫" 의 크기 비교가 없다.
(b) 이 스크립트가 답하는 질문
    y = 전이 거리 (log_euclid 기본, --y cos) 를 위치·T·status 로 설명하는 모형을 포개어 적합하고, status 가 더하는 설명력(ΔR²) 과 그 위치 의존성을 본다.
(c) 직접 비교 설계
    성공·실패를 한 모형에 넣고(fail 지시변수) T 를 범주형 공변량으로 반드시 넣는다 — stats.py 에서 T 를 안 맞추면 GSM 부호가 뒤집혔다.
    T 없는 모형은 Simpson 확인용으로만 적합한다. 데이터셋별 분기 없음 (BabyAI 는 T=5 단일값이라 C(T) 열이 자동으로 사라진다).

입력
    <TRANSITION_OUTPUT>/<dataset>/table_long.parquet  (episode, status, is_test, T, pos, euclid, log_euclid, cos, theta, align; k = 1..T−1 행만)
    --subset all | test (is_test==1).  --min-fail (기본 20): 에피소드 기준 실패 n < min_fail 인 T 층은 제외하고 meta.json 에 기록 (stats.py 와 같은 규칙).

변수
    fail       = 1 − status  (1 실패, 0 성공). 계수 < 0 이면 실패 쪽 거리가 작다.  ※ 표의 status 는 1 성공이라 부호를 뒤집어 넣는다.
    position   C(pos), pos = k (전이 k→k+1), 기준 pos=1.  --pos-encoding relative 면 rel = k/(T−1) ∈ (0,1] 연속 변수로 바꾼다
               (적합 실패·특이행렬 때 자동 전환; 어느 쪽을 썼는지 meta.json pos_encoding).
    T          C(T) 범주형. pos 와 T 는 삼각형(pos ≤ T−1) 으로 비는 셀이 있지만 설계행렬은 full rank 다 (meta.json design_rank).

모형 (statsmodels MixedLM, 에피소드별 random intercept, ML 적합 (reml=False; LRT 때문), optimizer 순서 --methods 기본 powell → lbfgs)
    M0     y ~ C(pos) + C(T)                                   status 없음
    M1     y ~ C(pos) + C(T) + fail                            주효과
    M2     y ~ C(pos) + C(T) + fail + C(pos):fail              교호
    M_noT  y ~ C(pos) + fail + C(pos):fail                     T 없음 (Simpson 확인용)
    M1_noT y ~ C(pos) + fail                                   T 없음 주효과 (M1 과 같은 꼴로 부호 비교하기 위해 추가)
    random intercept 분산이 0 (경계) 으로 추정되면 meta.json boundary=true 로 적고 모형은 그대로 쓴다 (고정효과 추정은 OLS 와 일치, conditional R² = marginal R²).
    lbfgs 는 경계에서 헤시안이 특이해 실패하는 일이 있어 powell 을 먼저 쓴다. 억지로 수렴시키지 않는다: 전 optimizer 가 실패하면 relative 인코딩으로 한 번 더, 그래도 실패하면 멈춘다.

검정·설명력
    LRT       M0 vs M1 (status 가 거리 설명에 기여하나), M1 vs M2 (위치마다 다르게 기여하나). LR = 2(ℓ₁ − ℓ₀), df = 고정효과 모수 차, p = χ² 상단 꼬리.
    R²        Nakagawa & Schielzeth (2013):  marginal R²_m = σ²_f / (σ²_f + σ²_u + σ²_e),  conditional R²_c = (σ²_f + σ²_u) / (σ²_f + σ²_u + σ²_e)
              σ²_f = Var(Xβ̂) (표본 분산), σ²_u = random intercept 분산, σ²_e = 잔차 분산.
    분산 분해  R²_m(M0) = 위치+T 몫,  R²_m(M1) − R²_m(M0) = status 몫,  R²_m(M2) − R²_m(M1) = 교호 몫.  이 세 숫자가 항목 3 의 답.
    계수       fail 주효과 (M1, M1_noT) 와 95 % CI, exp(coef) (y=log_euclid 면 "실패가 성공 대비 몇 배").
              M2 의 위치별 status 효과 = β_fail + β_{pos k : fail} (pos 1 은 β_fail), 분산은 cov_params 로. 그림은 이것.
              M2 와 M_noT 의 fail 계수는 pos=1 에서의 효과라는 점에 주의 (교호가 있으면 주효과 = 기준 위치 효과).
    Simpson 확인  M1 fail 계수와 M1_noT fail 계수의 부호 (GSM: T 를 넣으면 음수, 빼면 양수여야 함). 뒤집히지 않으면 멈추고 보고 (--no-stop 으로 계속).

산출물 (--out, 기본 metric/transition/output/<dataset>/lmm/)   ※ lmm_models.csv 가 있으면 --force 없이는 중단.  y=cos 이면 파일명에 _cos 가 붙는다.
    lmm_models.csv  dataset, y, subset, model, formula, n_obs, n_episodes, loglik, AIC, R2_marginal, R2_conditional, var_fixed, var_re, var_resid, converged, boundary, method
    lmm_tests.csv   dataset, y, subset, test (M0vM1 | M1vM2), LR, df, p
    lmm_coef.csv    dataset, y, subset, model, term, coef, se, ci_lo, ci_hi, p, exp_coef, exp_lo, exp_hi
                    + model=M2_effect / M_noT_effect 행: term=pos{k} 의 위치별 status 효과 (β_fail + β_{k:fail})
    meta.json       제외 층(subset 별), 수렴·경계·경고, pos_encoding, design_rank, Simpson 확인, 실행 시각, 실행 시간
    그림 (metric/transition/figures/<dataset>/)
        lmm_status_by_position.png   M2 위치별 status 효과 ± 95 % CI, 0 기준선, 오른쪽 축 라벨에 exp−1 (%). subset 마다 패널.
        lmm_resid_qq.png             M2 조건부 잔차 (y − Xβ̂ − û) QQ. 심하게 벗어나면 보고만 한다.

Usage (레포 루트, cot_llm313. CPU, 데이터셋당 1–5 분)
    python metric/transition/lmm.py --dataset plan decompose gsmplus gsm8k --subset all test
    python metric/transition/lmm.py --dataset gsmplus --y cos --force
    python metric/transition/lmm.py --dataset gsmplus --pos-encoding relative --force
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import TRANSITION_OUT, TRANSITION_OUTPUT, DATASET_NAME, COLOR   # noqa: E402

MODELS = {                                   # {pos} 는 인코딩에 따라 "C(pos)" 또는 "rel" 로 치환
    "M0":     "{pos} + C(T)",
    "M1":     "{pos} + C(T) + fail",
    "M2":     "{pos} + C(T) + fail + {pos}:fail",
    "M_noT":  "{pos} + fail + {pos}:fail",
    "M1_noT": "{pos} + fail",
}
TESTS = (("M0vM1", "M0", "M1"), ("M1vM2", "M1", "M2"))
BOUNDARY_EPS = 1e-6


# ---------------------------------------------------------------- 적합

def fit_one(formula: str, df: pd.DataFrame, methods: list[str]):
    """optimizer 를 순서대로 시도. 반환 (result | None, method | None, warnings list, error str | None)."""
    err = None
    for meth in methods:
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                res = smf.mixedlm(formula, df, groups=df["episode"]).fit(reml=False, method=[meth])
            return res, meth, sorted({str(x.message).splitlines()[0][:90] for x in w}), None
        except Exception as e:                                           # 경계에서 헤시안 특이 (LinAlgError) 등
            err = f"{meth}: {type(e).__name__}: {str(e)[:80]}"
    return None, None, [], err


def nakagawa(res) -> dict:
    X = res.model.exog
    var_f = float(np.var(X @ res.fe_params.to_numpy(), ddof=1))
    var_u = float(res.cov_re.iloc[0, 0])
    var_e = float(res.scale)
    tot = var_f + var_u + var_e
    return dict(var_fixed=var_f, var_re=var_u, var_resid=var_e, R2_marginal=var_f / tot, R2_conditional=(var_f + var_u) / tot)


def coef_rows(res, model: str) -> list[dict]:
    fe = res.fe_params
    bse = res.bse_fe
    rows = []
    for term in fe.index:
        c, s = float(fe[term]), float(bse[term])
        lo, hi = c - 1.96 * s, c + 1.96 * s
        p = float(2 * sps.norm.sf(abs(c / s))) if s > 0 else np.nan
        rows.append(dict(model=model, term=term, coef=c, se=s, ci_lo=lo, ci_hi=hi, p=p, exp_coef=np.exp(c), exp_lo=np.exp(lo), exp_hi=np.exp(hi)))
    return rows


def position_effects(res, model: str, positions: list[int], encoding: str) -> list[dict]:
    """위치별 status 효과 = β_fail + β_{pos k : fail}. relative 인코딩이면 rel = k/(T−1) 값은 T 마다 달라 위치별로 못 쓰고 fail + rel:fail 의 기울기만 적는다."""
    fe = res.fe_params
    C = res.cov_params().loc[fe.index, fe.index]
    rows = []
    if encoding == "relative":
        for term in fe.index:
            if "fail" in term:
                c, s = float(fe[term]), float(np.sqrt(C.loc[term, term]))
                rows.append(dict(model=f"{model}_effect", term=term, coef=c, se=s, ci_lo=c - 1.96 * s, ci_hi=c + 1.96 * s,
                                 p=float(2 * sps.norm.sf(abs(c / s))), exp_coef=np.exp(c), exp_lo=np.exp(c - 1.96 * s), exp_hi=np.exp(c + 1.96 * s)))
        return rows
    for k in positions:
        terms = ["fail"] + ([f"C(pos)[T.{k}]:fail"] if k != positions[0] else [])
        terms = [t for t in terms if t in fe.index]
        a = pd.Series(0.0, index=fe.index); a[terms] = 1.0
        c = float(a @ fe); s = float(np.sqrt(a @ C @ a))
        rows.append(dict(model=f"{model}_effect", term=f"pos{k}", coef=c, se=s, ci_lo=c - 1.96 * s, ci_hi=c + 1.96 * s,
                         p=float(2 * sps.norm.sf(abs(c / s))) if s > 0 else np.nan, exp_coef=np.exp(c), exp_lo=np.exp(c - 1.96 * s), exp_hi=np.exp(c + 1.96 * s)))
    return rows


# ---------------------------------------------------------------- 그림

def draw_effects(panels: list[tuple[str, pd.DataFrame]], path: Path, title: str, ylab: str):
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6), squeeze=False)
    for ax, (subset, eff) in zip(axes[0], panels):
        x = np.arange(len(eff))
        ax.axhline(0, color="0.5", lw=0.8)
        ax.errorbar(x, eff["coef"], yerr=[eff["coef"] - eff["ci_lo"], eff["ci_hi"] - eff["coef"]], fmt="o", color=COLOR["failure"], ms=5, capsize=3, lw=1.2)
        for xi, (c, p) in enumerate(zip(eff["coef"], eff["p"])):
            ax.annotate(f"{100 * (np.exp(c) - 1):+.1f}%" + ("*" if p < 0.05 else ""), (xi, c), textcoords="offset points", xytext=(6, 4), fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels([f"S{t[3:]}→S{int(t[3:]) + 1}" for t in eff["term"]], fontsize=8)
        ax.set_title(f"subset={subset}", fontsize=9); ax.set_ylabel(ylab, fontsize=8)
        ax.grid(axis="y", alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def draw_qq(resids: list[tuple[str, np.ndarray]], path: Path, title: str):
    fig, axes = plt.subplots(1, len(resids), figsize=(3.8 * len(resids), 3.6), squeeze=False)
    for ax, (subset, r) in zip(axes[0], resids):
        r = r[np.isfinite(r)]
        (osm, osr), (slope, intercept, _) = sps.probplot(r, dist="norm")
        ax.plot(osm, osr, ".", ms=2, color="0.3", alpha=0.5)
        ax.plot(osm, slope * np.asarray(osm) + intercept, color=COLOR["success"], lw=1)
        sk, ku = sps.skew(r), sps.kurtosis(r)
        ax.set_title(f"subset={subset}  n={len(r)}  skew {sk:+.2f}  ex.kurt {ku:+.2f}", fontsize=8)
        ax.set_xlabel("theoretical quantiles", fontsize=8); ax.set_ylabel("conditional residual", fontsize=8)
        ax.grid(alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- main

def run_dataset(dataset: str, a) -> None:
    t0 = time.time()
    tdir = TRANSITION_OUTPUT / dataset
    long = pd.read_parquet(tdir / "table_long.parquet")
    out = (a.out or TRANSITION_OUTPUT) / dataset / "lmm"
    sfx = "" if a.y == "log_euclid" else f"_{a.y}"
    if (out / f"lmm_models{sfx}.csv").exists() and not a.force:
        raise SystemExit(f"{out}/lmm_models{sfx}.csv 가 이미 있다 — --force 로 덮어쓴다")
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = (a.out / dataset / "lmm") if a.out else TRANSITION_OUT / dataset
    fig_dir.mkdir(parents=True, exist_ok=True)

    long = long.assign(fail=(1 - long["status"].astype(int)).astype(int), pos=long["pos"].astype(int), T=long["T"].astype(int))
    long["rel"] = long["pos"] / (long["T"] - 1)
    model_rows, test_rows, coef_rows_all, meta_sub, panels, qqs = [], [], [], {}, [], []

    for subset in a.subset:
        df = long if subset == "all" else long[long.is_test == 1]
        # --min-fail: 에피소드 기준 실패 n < min_fail 인 T 층 제외
        ep = df.drop_duplicates("episode")[["episode", "T", "fail"]]
        nf = ep.groupby("T")["fail"].sum(); ns = ep.groupby("T").size() - nf
        dropped = {int(t): f"n_fail={int(nf[t])}<{a.min_fail}" for t in nf.index if nf[t] < a.min_fail}
        df = df[~df["T"].isin(list(dropped))].reset_index(drop=True)
        strata = {int(t): {"n_s": int(ns[t]), "n_f": int(nf[t])} for t in nf.index}
        positions = sorted(df["pos"].unique())
        print(f"[{dataset}/{subset}] y={a.y} rows {len(df)} episodes {df.episode.nunique()} strata {strata} dropped {dropped}")

        encoding = a.pos_encoding
        fits, info = {}, {}
        for attempt in range(2):
            pos_term = "C(pos)" if encoding == "absolute" else "rel"
            ok = True
            for name, rhs in MODELS.items():
                formula = f"{a.y} ~ " + rhs.format(pos=pos_term)
                res, meth, warns, err = fit_one(formula, df, a.methods)
                if res is None:
                    print(f"  {name}: 적합 실패 ({err})"); ok = False; break
                rank = int(np.linalg.matrix_rank(res.model.exog))
                if rank < res.model.exog.shape[1]:
                    print(f"  {name}: 설계행렬 rank {rank} < {res.model.exog.shape[1]} (특이)"); ok = False; break
                fits[name] = (res, formula)
                info[name] = dict(method=meth, converged=bool(res.converged), boundary=bool(res.cov_re.iloc[0, 0] < BOUNDARY_EPS),
                                  warnings=warns, design_rank=rank, n_fixed=int(len(res.fe_params)))
            if ok:
                break
            if attempt == 0 and encoding == "absolute":
                print(f"  → relative 위치 인코딩으로 다시 시도"); encoding = "relative"; fits, info = {}, {}
            else:
                raise SystemExit(f"[{dataset}/{subset}] 적합 실패 — 멈춘다")

        for name, (res, formula) in fits.items():
            nk = nakagawa(res)
            model_rows.append(dict(dataset=dataset, y=a.y, subset=subset, model=name, formula=formula, n_obs=int(res.nobs), n_episodes=int(df.episode.nunique()),
                                   loglik=float(res.llf), AIC=float(-2 * res.llf + 2 * (len(res.params))), **nk,
                                   converged=info[name]["converged"], boundary=info[name]["boundary"], method=info[name]["method"]))
            for r in coef_rows(res, name):
                coef_rows_all.append(dict(dataset=dataset, y=a.y, subset=subset, **r))
            if name in ("M2", "M_noT"):
                for r in position_effects(res, name, positions, encoding):
                    coef_rows_all.append(dict(dataset=dataset, y=a.y, subset=subset, **r))
            print(f"  {name:<7} {info[name]['method']:<6} conv {str(info[name]['converged']):<5} boundary {str(info[name]['boundary']):<5} "
                  f"llf {res.llf:10.1f}  R2m {nk['R2_marginal']:.4f}  R2c {nk['R2_conditional']:.4f}  var_re {nk['var_re']:.2e}"
                  + (f"  fail {res.fe_params['fail']:+.4f} ± {1.96 * res.bse_fe['fail']:.4f}" if "fail" in res.fe_params.index else ""))

        for tname, m0, m1 in TESTS:
            r0, r1 = fits[m0][0], fits[m1][0]
            LR = float(2 * (r1.llf - r0.llf)); dof = int(len(r1.fe_params) - len(r0.fe_params))
            p = float(sps.chi2.sf(max(LR, 0), dof))
            test_rows.append(dict(dataset=dataset, y=a.y, subset=subset, test=tname, LR=LR, df=dof, p=p))
            print(f"  LRT {tname}: LR {LR:.2f} df {dof} p {p:.3g}")

        R = {n: nakagawa(fits[n][0])["R2_marginal"] for n in ("M0", "M1", "M2")}
        decomp = {"position_T": R["M0"], "status": R["M1"] - R["M0"], "interaction": R["M2"] - R["M1"]}
        f1, f1n = fits["M1"][0], fits["M1_noT"][0]
        simpson = dict(fail_M1=float(f1.fe_params["fail"]), fail_M1_noT=float(f1n.fe_params["fail"]),
                       flipped=bool(np.sign(f1.fe_params["fail"]) != np.sign(f1n.fe_params["fail"])), T_levels=int(df["T"].nunique()))
        print(f"  분산 분해 (R²_m): 위치+T {decomp['position_T']:.4f} | status {decomp['status']:.5f} | 교호 {decomp['interaction']:.5f}")
        print(f"  Simpson: fail M1 {simpson['fail_M1']:+.4f} (exp {np.exp(simpson['fail_M1']):.3f})  M1_noT {simpson['fail_M1_noT']:+.4f} (exp {np.exp(simpson['fail_M1_noT']):.3f})  flipped {simpson['flipped']}")
        meta_sub[subset] = dict(n_obs=len(df), n_episodes=int(df.episode.nunique()), strata=strata, dropped=dropped, pos_encoding=encoding,
                                positions=[int(p) for p in positions], fits=info, decomposition=decomp, simpson=simpson)

        eff = pd.DataFrame([r for r in coef_rows_all if r["subset"] == subset and r["model"] == "M2_effect"])
        if encoding == "absolute":
            panels.append((subset, eff))
        qqs.append((subset, np.asarray(fits["M2"][0].resid)))

    pd.DataFrame(model_rows).to_csv(out / f"lmm_models{sfx}.csv", index=False)
    pd.DataFrame(test_rows).to_csv(out / f"lmm_tests{sfx}.csv", index=False)
    pd.DataFrame(coef_rows_all).to_csv(out / f"lmm_coef{sfx}.csv", index=False)
    if panels:
        draw_effects(panels, fig_dir / f"lmm_status_by_position{sfx}.png",
                     f"{DATASET_NAME[dataset]} · M2 status effect by position (fail − success, {a.y}; C(T) adjusted) ± 95% CI", f"Δ {a.y} (fail − success)")
    draw_qq(qqs, fig_dir / f"lmm_resid_qq{sfx}.png", f"{DATASET_NAME[dataset]} · M2 conditional residuals ({a.y})")

    stop = any(ms["simpson"]["T_levels"] > 1 and not ms["simpson"]["flipped"] for ms in meta_sub.values())
    meta = dict(dataset=dataset, y=a.y, table=str(tdir / "table_long.parquet"), subsets=meta_sub, methods=a.methods, min_fail=a.min_fail,
                simpson_stop=stop, created=datetime.now().isoformat(timespec="seconds"), elapsed_s=round(time.time() - t0, 1))
    json.dump(meta, open(out / f"meta{sfx}.json", "w"), indent=1, ensure_ascii=False)
    print(f"[{dataset}] saved → {out}/  {meta['elapsed_s']}s")
    if stop and not a.no_stop:
        raise SystemExit(f"[{dataset}] T 가 여러 값인데 M1 vs M1_noT 의 fail 부호가 안 뒤집혔다 — 멈춘다 (--no-stop 으로 계속)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", nargs="+", required=True, choices=list(DATASET_NAME))
    ap.add_argument("--y", default="log_euclid", choices=["log_euclid", "cos"])
    ap.add_argument("--subset", nargs="+", default=["all"], choices=["all", "test"])
    ap.add_argument("--min-fail", type=int, default=20)
    ap.add_argument("--pos-encoding", default="absolute", choices=["absolute", "relative"])
    ap.add_argument("--methods", nargs="+", default=["powell", "lbfgs"], help="MixedLM optimizer 순서")
    ap.add_argument("--no-stop", action="store_true", help="Simpson 부호가 안 뒤집혀도 멈추지 않는다")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="산출물 루트 (기본 metric/transition/output; <dataset>/lmm/ 가 붙는다)")
    a = ap.parse_args()
    for ds in a.dataset:
        run_dataset(ds, a)


if __name__ == "__main__":
    main()
