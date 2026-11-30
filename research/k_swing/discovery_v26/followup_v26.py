"""Fixed development-only diagnostics. No individual-security outputs."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .market_patterns import array_labels
from .candidate_study import day_metrics,rank_ic
from ..indicators_v26 import compute

BLOCKS=((2019,2020),(2021,2022))

def mean(x):
    x=np.asarray(x,dtype=float)
    return float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else np.nan

def corr(a,b):
    a=a-a.mean();b=b-b.mean()
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(a@b/den,-1,1)) if den>0 else np.nan

def association(x,z):
    mask=np.isfinite(x)&np.isfinite(z)
    n=int(mask.sum())
    if n<100:return np.nan,np.nan,np.nan,n
    a=x[mask];b=z[mask]
    if np.unique(a).size<2 or np.unique(b).size<2:return np.nan,np.nan,np.nan,n
    ar=rankdata(a);br=rankdata(b)
    bins=np.minimum(9,((ar-1)*10/n).astype(int))*10+np.minimum(9,((br-1)*10/n).astype(int))
    joint=np.bincount(bins,minlength=100).reshape(10,10)/n
    independent=joint.sum(1)[:,None]*joint.sum(0)[None,:]
    ok=joint>0
    mi=float(np.sum(joint[ok]*np.log(joint[ok]/independent[ok])))
    return corr(a,b),corr(ar,br),mi,n

def residual(x,y,controls):
    mask=np.isfinite(x)&np.isfinite(y)&np.isfinite(controls).all(1)
    n=int(mask.sum())
    if n<max(100,2*(controls.shape[1]+2)):return np.nan,np.nan,n,"insufficient"
    a=rankdata(np.column_stack([x[mask],y[mask],controls[mask]]),axis=0)/n
    z=np.column_stack([np.ones(n),a[:,2:]])
    beta,_,rank,_=np.linalg.lstsq(z,a[:,:2],rcond=None)
    if rank<z.shape[1]:return np.nan,np.nan,n,"rank_deficient"
    raw=corr(a[:,0],a[:,1])
    e=a[:,:2]-z@beta
    if np.min(np.std(e,axis=0))<=1e-12 or not np.isfinite(raw):return raw,np.nan,n,"constant"
    return raw,corr(e[:,0],e[:,1]),n,"valid"

def regimes(market):
    trend=market.rolling(20,min_periods=20).sum()
    vol=market.rolling(20,min_periods=20).std()
    prior=vol.shift(1).rolling(252,min_periods=252).median()
    a=np.where(trend.isna(),"unknown",np.where(trend>.02,"up",np.where(trend<-.02,"down","sideways")))
    b=np.where(vol.isna()|prior.isna(),"unknown",np.where(vol>prior,"high","low"))
    return pd.DataFrame({"trend":a,"volatility":b},index=market.index)

def contrast(x,y):
    valid=np.isfinite(x)&np.isfinite(y)
    a=x[valid];b=y[valid]
    up=b>=.05;down=b<=-.05
    if len(a)<100 or up.sum()<20 or down.sum()<20:return np.nan
    ranks=rankdata(a)/len(a)
    return float(ranks[up].mean()-ranks[down].mean())

def run(p,scale,dates,codes,eligible,cube,names,reps,prepared,out):
    years=prepared[3]; y=array_labels(*prepared,10); e=prepared[2]
    close=p.close.where(p.traded).div(scale)
    market=np.log(close.where(close>0)).diff().where(eligible).mean(axis=1)
    cand=compute(close.loc[:,codes],p.amount.where(p.traded).loc[:,codes],market,20)
    X={k:np.where(e,v.loc[dates,codes].to_numpy(dtype=float),np.nan) for k,v in cand.items()}
    turnover=p.amount.where(p.close.notna()).fillna(0).rolling(20,min_periods=20).mean().loc[dates,codes].to_numpy(dtype=float)
    rg=regimes(market).loc[dates].to_numpy()
    idx=list(dict.fromkeys(reps+[names.index("legacy__ret_20"),names.index("legacy__volatility_20")]))
    del close,cand
    def b_track():
        daily=np.array([[contrast(cube[i,:,j],y[i]) for j in range(len(names))] for i in range(len(years))])
        rows=[]
        for a,b in BLOCKS:
            d=daily[(years>=a)&(years<=b)]
            for j,name in enumerate(names):rows.append(dict(period=f"{a}-{b}",feature=name,rank_difference=mean(d[:,j]),days=int(np.isfinite(d[:,j]).sum())))
        return pd.DataFrame(rows)
    def c_track():
        rows=[]
        for k,x in X.items():
            for j in reps:
                daily=np.array([association(x[i],cube[i,:,j]) for i in range(len(years))])
                for a,b in BLOCKS:
                    d=daily[(years>=a)&(years<=b)]
                    def med(v):return float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else np.nan
                    rows.append(dict(period=f"{a}-{b}",candidate=k,control=names[j],pearson=med(d[:,0]),spearman=med(d[:,1]),mi_nats=med(d[:,2]),days=int(np.isfinite(d[:,1]).sum()),paired_rows=int(d[:,3].sum())))
        return pd.DataFrame(rows)
    def d_track():
        rows=[]
        for i,year in enumerate(years):
            z=np.column_stack([cube[i][:,idx],turnover[i]])
            for k,x in X.items():
                raw,res,n,status=residual(x[i],y[i],z)
                rows.append((int(year),k,raw,res,n,status))
        daily=pd.DataFrame(rows,columns=["year","candidate","raw_ic","residual_ic","n","status"])
        result=[]
        for a,b in BLOCKS:
            for k,g in daily[daily.year.between(a,b)].groupby("candidate"):
                result.append(dict(period=f"{a}-{b}",candidate=k,raw_ic=mean(g.raw_ic),residual_ic=mean(g.residual_ic),days=int(g.residual_ic.count()),paired_rows=int(g.n.sum()),insufficient=int(g.status.eq("insufficient").sum()),rank_deficient=int(g.status.eq("rank_deficient").sum()),constant=int(g.status.eq("constant").sum()),controls=len(idx)+1))
        return pd.DataFrame(result)
    def regime_track():
        rows=[]
        for k,x in X.items():
            daily=np.array([day_metrics(x[i],y[i],X["K01"][i])[1] for i in range(len(years))])
            for a,b in BLOCKS:
                for j,kind in enumerate(("trend","volatility")):
                    for state in sorted(set(rg[:,j])):
                        mask=(years>=a)&(years<=b)&(rg[:,j]==state)
                        d=daily[mask]
                        rows.append(dict(period=f"{a}-{b}",candidate=k,regime_type=kind,regime=state,days=int(np.isfinite(d[:,0]).sum()),ic=mean(d[:,0]),icir=mean(d[:,0])/np.std(d[:,0][np.isfinite(d[:,0])],ddof=1) if np.isfinite(d[:,0]).sum()>1 and np.std(d[:,0][np.isfinite(d[:,0])],ddof=1)>0 else np.nan,top_mean=mean(d[:,1]),top_downside=mean(d[:,2]),spread=mean(d[:,5])))
        return pd.DataFrame(rows)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs={k:pool.submit(fn) for k,fn in (("rank_contrast",b_track),("candidate_association",c_track),("residual_ic",d_track),("regime",regime_track))}
        results={}
        for k,job in jobs.items():
            result=job.result();result.to_csv(out/f"{k}.csv",index=False);results[k]=result
            print(f"FOLLOWUP {k}: {len(result)} aggregate rows",flush=True)
    d=results["residual_ic"]
    summary={"residual":json.loads(d.to_json(orient="records")),"controls":len(idx)+1,"original_raw_gate_candidate":"K02","residual_gate_pass":bool(len(d[d.candidate=="K02"])==2 and d[d.candidate=="K02"].days.ge(40).all() and d[d.candidate=="K02"].residual_ic.gt(0).all()),"holdout_read":False,"portfolio_test_pending":True}
    (out/"followup_summary.json").write_text(json.dumps(summary,allow_nan=False,indent=2))
    print("FOLLOWUP_SUMMARY "+json.dumps(summary,allow_nan=False),flush=True)
