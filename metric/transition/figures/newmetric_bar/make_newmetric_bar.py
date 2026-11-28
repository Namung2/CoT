import json, numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT="/home/sunwoolee/cot/metric/transition/output"
FIG="/home/sunwoolee/cot/metric/transition/figures/newmetric_bar"
import os; os.makedirs(FIG, exist_ok=True); os.makedirs(f"{OUT}/newmetric_bar", exist_ok=True)
DS=["plan","decompose","gsmplus","gsm8k"]
METRICS=[("L","L (total path length)"),("normD","Euclidean distance (start→end)"),("tortuosity","tortuosity (L / Euclidean distance)"),
         ("sum_theta","sum_theta (rad)"),("mean_theta","mean_theta (rad)")]
NAME={"L":"L","normD":"euclid_start_end","tortuosity":"tortuosity","sum_theta":"sum_theta","mean_theta":"mean_theta"}

def strat_mwu_p(x_s, x_f, T_s, T_f):
    # van Elteren-type stratified Wilcoxon: sum of standardized U over strata (T>=20 fail per stratum)
    z_num=0; z_den=0; used=[]
    for t in sorted(set(T_s)|set(T_f)):
        a=x_s[T_s==t]; b=x_f[T_f==t]
        if len(a)<20 or len(b)<20: continue
        n1,n2=len(a),len(b)
        U=stats.mannwhitneyu(a,b,alternative="two-sided").statistic
        allv=np.concatenate([a,b]); _,cnt=np.unique(allv,return_counts=True)
        N=n1+n2; tie=(cnt**3-cnt).sum()
        var=n1*n2/12*((N+1)-tie/(N*(N-1)))
        w=1/(N+1)
        z_num+=w*(U-n1*n2/2); z_den+=w*w*var; used.append(int(t))
    z=z_num/np.sqrt(z_den); return 2*stats.norm.sf(abs(z)), used, z

rows=[]; shrows=[]
for ds in DS:
    w=pd.read_parquet(f"{OUT}/{ds}/table_wide.parquet")
    st=pd.read_csv(f"{OUT}/{ds}/stats/stats.csv")
    s=w[w.status==1]; f=w[w.status==0]
    fig,axes=plt.subplots(1,5,figsize=(14.5,3.6))
    for ax,(m,label) in zip(axes,METRICS):
        a=s[m].dropna().values; b=f[m].dropna().values
        Ta=s.loc[s[m].notna(),"T"].values; Tb=f.loc[f[m].notna(),"T"].values
        ms,mf=a.mean(),b.mean(); ses,sef=a.std(ddof=1)/np.sqrt(len(a)), b.std(ddof=1)/np.sqrt(len(b))
        p_mwu=stats.mannwhitneyu(a,b,alternative="two-sided").pvalue
        p_strat,used,z_strat=strat_mwu_p(a,b,Ta,Tb)
        # within-T mean difference, weighted by failure count of each used stratum
        wd=0; wn=0
        for t in used:
            da=a[Ta==t].mean(); db=b[Tb==t].mean(); nf=(Tb==t).sum(); wd+=nf*(db-da); wn+=nf
        within_T_diff=wd/wn if wn else np.nan
        r=st[(st.subset=="all")&(st.metric==m)&(st.kind=="raw")]
        p_perm=float(r.p_perm.iloc[0]) if len(r) else np.nan
        rows.append(dict(dataset=ds,metric=NAME[m],n_succ=len(a),n_fail=len(b),succ_mean=ms,succ_se=ses,fail_mean=mf,fail_se=sef,
                         diff_fail_minus_succ=mf-ms,diff_pct=100*(mf-ms)/ms,p_mwu=p_mwu,p_mwu_T_strat=p_strat,z_T_strat_fail_minus_succ=-z_strat,within_T_diff_fail_minus_succ=within_T_diff,strata=used,p_perm_T_strat_statspy=p_perm))
        ax.bar([0,1],[ms,mf],yerr=[1.96*ses,1.96*sef],color=["#d62728","#1f77b4"],capsize=4,width=0.6)
        ax.set_xticks([0,1]); ax.set_xticklabels([f"success\nn={len(a)}",f"failure\nn={len(b)}"])
        ax.set_title(label,fontsize=10)
        lo=min(ms-1.96*ses,mf-1.96*sef); hi=max(ms+1.96*ses,mf+1.96*sef); pad=(hi-lo)*0.8+1e-9
        ax.set_ylim(lo-pad, hi+pad)
    fig.suptitle(f"{ds}: success vs failure, mean ± 95% CI (all episodes)",fontsize=10)
    fig.tight_layout(); fig.savefig(f"{FIG}/{ds}_succ_fail_bar.png",dpi=130); plt.close(fig)

    if ds.startswith("gsm"):
        Ts=[t for t in sorted(w["T"].unique()) if (f["T"]==t).sum()>=20]
        fig,axes=plt.subplots(1,5,figsize=(14.5,3.6))
        for ax,(m,label) in zip(axes,METRICS):
            xs=np.arange(len(Ts)); txt=[]
            for j,(name,g,c) in enumerate([("success",s,"#d62728"),("failure",f,"#1f77b4")]):
                mu=[];er=[]
                for t in Ts:
                    v=g.loc[g["T"]==t,m].dropna().values
                    mu.append(v.mean() if len(v) else np.nan); er.append(1.96*v.std(ddof=1)/np.sqrt(len(v)) if len(v)>1 else 0)
                ax.bar(xs+(j-0.5)*0.38,mu,yerr=er,width=0.36,color=c,capsize=2,label=name)
            allmu=[p_.get_height() for p_ in ax.patches if p_.get_height()==p_.get_height()]; lo=min(allmu); hi=max(allmu)
            lo=lo-(hi-lo)*0.25-1e-9; top=hi+(hi-lo)*0.25
            ax.set_ylim(lo,top)
            ax.set_xticks(xs); ax.set_xticklabels([f"T={t}" for t in Ts],fontsize=8); ax.set_title(label,fontsize=10)
        axes[0].legend(fontsize=8,loc="upper left")
        fig.suptitle(f"{ds}: success vs failure within each T (mean ± 95% CI; strata with ≥20 failures)",fontsize=10)
        fig.tight_layout(); fig.savefig(f"{FIG}/{ds}_by_T_bar.png",dpi=130); plt.close(fig)


tab=pd.DataFrame(rows); tab.to_csv(f"{OUT}/newmetric_bar/succ_fail_table.csv",index=False)
pd.set_option("display.width",250); pd.set_option("display.max_columns",30)
print(tab.to_string(float_format=lambda x: f"{x:.3g}")); 
