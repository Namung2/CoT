import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT="/home/sunwoolee/cot/metric/transition/output"; FIG="/home/sunwoolee/cot/metric/transition/figures/newmetric_bar"
METRICS=[("L","L (total path length)"),("normD","Euclidean distance (start→end)"),("tortuosity","tortuosity (L / Euclidean distance)"),("sum_theta","sum_theta (rad)"),("mean_theta","mean_theta (rad)")]
RED,BLUE="#d62728","#1f77b4"
fig,axes=plt.subplots(4,5,figsize=(15,12))
for i,ds in enumerate(["plan","decompose","gsmplus","gsm8k"]):
    w=pd.read_parquet(f"{OUT}/{ds}/table_wide.parquet"); s=w[w.status==1]; f=w[w.status==0]
    if ds in("plan","decompose"): groups=[("",w)]
    else: groups=[(f"T={t}",w[w["T"]==t]) for t in sorted(w["T"].unique()) if (f["T"]==t).sum()>=20 and t>=3]
    for j,(m,label) in enumerate(METRICS):
        ax=axes[i,j]; xs=np.arange(len(groups)); hs=[]
        for k,(name,c) in enumerate([("success",RED),("failure",BLUE)]):
            mu=[];er=[]
            for _,g in groups:
                v=g[g.status==(1 if name=="success" else 0)][m].dropna().values
                mu.append(v.mean()); er.append(1.96*v.std(ddof=1)/np.sqrt(len(v)))
            ax.bar(xs+(k-0.5)*0.38,mu,yerr=er,width=0.36,color=c,capsize=3,label=name); hs+=[a-b for a,b in zip(mu,er)]+[a+b for a,b in zip(mu,er)]
        lo,hi=min(hs),max(hs); pad=(hi-lo)*0.5+1e-9 if len(groups)==1 else (hi-lo)*0.12+1e-9
        ax.set_ylim(lo-pad,hi+pad)
        if len(groups)==1:
            ax.set_xticks([-0.19,0.19]); ax.set_xticklabels([f"success\nn={len(s)}",f"failure\nn={len(f)}"],fontsize=8)
        else:
            ax.set_xticks(xs); ax.set_xticklabels([f"{n}\n{(g.status==1).sum()}/{(g.status==0).sum()}" for n,g in groups],fontsize=7)
        if i==0: ax.set_title(label,fontsize=10)
        if j==0: ax.set_ylabel(ds+("" if len(groups)==1 else " (by T)"),fontsize=11,fontweight="bold")
axes[0,0].legend(fontsize=8,loc="upper left")
fig.suptitle("Whole-trajectory metrics: success (red) vs failure (blue), mean ± 95% CI; GSM within each T (strata with ≥20 failures, n = success/failure)",fontsize=11)
fig.tight_layout(); fig.savefig(f"{FIG}/all_datasets_bar.png",dpi=130)
