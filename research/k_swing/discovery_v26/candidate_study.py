"""Track C: fixed exploratory candidates, no portfolio or independent evaluation."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .market_correlation import load_market
from .market_patterns import prepare_labels,array_labels
from .predictive import pvalue,holm_primary
from ..pipeline import panel,config
from ..indicators_v26 import compute

HORIZONS=(1,3,5,10,20)
WINDOWS=(5,10,20,60)

def rank_ic(x,y):
    if len(x)<100:return np.nan
    a=rankdata(x); b=rankdata(y)
    a-=a.mean(); b-=b.mean()
    denom=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(a@b/denom,-1,1)) if denom>0 else np.nan

def day_metrics(x,y,baseline):
    mask=np.isfinite(x)&np.isfinite(y)
    a=x[mask]; b=y[mask]
    n=len(a)
    vals=np.full(7,np.nan)
    if n>=100 and np.unique(a).size>1:
        vals[0]=rank_ic(a,b)
        q=np.ceil(rankdata(a)/n*10)
        top=b[q==10]; bottom=b[q==1]
        if len(top):vals[1:4]=[top.mean(),(top<=-.05).mean(),(top>=.05).mean()]
        if len(bottom):vals[4]=bottom.mean()
        if len(top) and len(bottom):vals[5]=top.mean()-bottom.mean()
    common=mask&np.isfinite(baseline)
    if common.sum()>=100:
        vals[6]=rank_ic(x[common],y[common])-rank_ic(baseline[common],y[common])
    return n,vals

def evaluate(x,baseline,labels,years,eligible_count,feature):
    rows=[]
    for h,y in labels.items():
        ns=np.zeros(len(years),dtype=int)
        daily=np.full((len(years),7),np.nan)
        for i in range(len(years)):
            ns[i],daily[i]=day_metrics(x[i],y[i],baseline[i])
        for a,b in [(2019,2020),(2021,2022)]:
            block=(years>=a)&(years<=b)
            d=daily[block]
            avg=lambda v:float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else np.nan
            primary=feature.endswith("_20") and h==10
            rows.append(dict(feature=feature,horizon=h,period=f"{a}-{b}",primary=primary,
                ic=avg(d[:,0]),days=int(np.isfinite(d[:,0]).sum()),paired_rows=int(ns[block].sum()),
                eligible_rows=int(eligible_count[block].sum()),
                p=float(pvalue(pd.Series(d[:,0]))) if primary else np.nan,
                top_mean=avg(d[:,1]),top_downside=avg(d[:,2]),top_upside=avg(d[:,3]),
                bottom_mean=avg(d[:,4]),spread=avg(d[:,5]),
                common_ic_delta_vs_k01=avg(d[:,6]),common_days=int(np.isfinite(d[:,6]).sum())))
    return rows

def run(root,out):
    p=load_market(root)
    eligible=panel.universe(p,config.PRIMARY)
    dates=p.sessions[p.sessions.year>=2019]
    codes=eligible.columns[eligible.loc[dates].any()]
    scale=p.factor.cumprod()
    # Use all eligible market constituents for the benchmark; suspension is missing.
    close=p.close.where(p.traded).div(scale)
    op=p.open.div(scale)
    returns=np.log(close.where(close>0)).diff()
    market=returns.where(eligible).mean(axis=1)
    prepared=prepare_labels(op.loc[dates,codes],close.loc[dates,codes],eligible.loc[dates,codes])
    years=prepared[3]; mask=prepared[2]
    labels={h:array_labels(*prepared,h) for h in HORIZONS}
    counts=mask.sum(axis=1)
    close=close.loc[:,codes]
    amount=p.amount.where(p.traded).loc[:,codes]
    del p,scale,op,returns,eligible,prepared
    rows=[]
    for n in WINDOWS:
        features=compute(close,amount,market,n)
        arrays={k:np.where(mask,v.loc[dates,codes].to_numpy(dtype=float),np.nan) for k,v in features.items()}
        del features
        for v in arrays.values():v.setflags(write=False)
        with ThreadPoolExecutor(max_workers=4) as pool:
            tasks=[pool.submit(evaluate,x,arrays["K01"],labels,years,counts,f"{k}_{n}") for k,x in arrays.items()]
            for task in tasks:rows.extend(task.result())
        print(f"candidate window {n}: {len(rows)} aggregate rows",flush=True)
    result=pd.DataFrame(rows)
    if len(result)!=240:raise ValueError("Expected 120 combinations across two blocks")
    holm=holm_primary(result)
    primary=result[result.primary].copy()
    primary["holm_p"]=primary.feature.map(holm)
    gates=[]
    for name,g in primary.groupby("feature"):
        passes=bool(len(g)==2 and g.days.ge(40).all() and g.ic.gt(0).all() and g.holm_p.lt(.05).all())
        gates.append({"feature":name,"ic_gate_only":passes,"holm_p":float(holm[name])})
    out.mkdir(parents=True,exist_ok=True)
    result.to_csv(out/"candidate_metrics.csv",index=False)
    primary.to_csv(out/"primary_metrics.csv",index=False)
    meta={"status":"TRACK_C_ONLY","source_ref":config.MARCAP_REF,"input_years":list(range(2017,2023)),
        "combinations":120,"primary_combinations":6,"secondary_combinations":114,
        "sessions":len(years),"eligible_rows":int(counts.sum()),"holdout_read":False,
        "primary":json.loads(primary.to_json(orient="records")),"gates":gates,
        "incremental_gate_pending":True,"portfolio_test_pending":True,
        "notes":["Daily equal-weighted metrics; gross return proxy, not executable performance.",
        "Common IC delta uses the same finite candidate, K01 and outcome rows.",
        "Primary gates do not nominate a candidate until residual IC is verified.",
        "Corporate-action adjustment provisional; censored outcomes excluded from IC."]}
    (out/"candidate_summary.json").write_text(json.dumps(meta,indent=2,allow_nan=False),encoding="utf-8")
    print("TRACK_C_SUMMARY "+json.dumps(meta,allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--data",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True)
    args=a.parse_args();run(args.data,args.out)
