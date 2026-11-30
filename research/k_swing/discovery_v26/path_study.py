"""V28 fixed path candidates. Development-only, aggregate results."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .expanded_study import load_market,PERIODS,YEARS,metrics,passes,clean
from .causal_backtest import run as simulate
from .liquidity_v27 import compute as liquidity_compute
from .path_v28 import compute
from concurrent.futures import ThreadPoolExecutor
from .candidate_study import day_metrics,rank_ic
from .predictive import pvalue
from .market_patterns import array_labels
from ..indicators_v26 import compute as legacy_compute
from ..pipeline import panel,config,signals

CANDIDATES=("P01","P02","P03","P04","P05","P06")
BASELINES=("K01","K02","L01","L02")

def avg(v):
    v=np.asarray(v,dtype=float)
    return float(v[np.isfinite(v)].mean()) if np.isfinite(v).any() else np.nan

def diagnostic(x,y,cost,years,picks,dates):
    daily=np.full((len(years),8),np.nan)
    for i in range(len(years)):
        mask=np.isfinite(x[i])&np.isfinite(y[i])
        _,m=day_metrics(x[i],y[i],x[i])
        daily[i,:4]=m[:4]
        a=x[i,mask];b=y[i,mask]
        if len(a)>=100 and np.unique(a).size>1:
            top=rankdata(a)/len(a)>.9
            c=cost[i,mask]
            if top.any() and np.isfinite(c[top]).all():
                daily[i,4]=avg((1+b[top])*c[top]-1)
        if i and (years[i]-2019)//2==(years[i-1]-2019)//2:
            mask2=np.isfinite(x[i])&np.isfinite(x[i-1])
            daily[i,5]=rank_ic(x[i,mask2],x[i-1,mask2])
            prev=set(picks.get(dates[i-1],[]));cur=set(picks.get(dates[i],[]))
            if cur and prev:daily[i,6]=1-len(cur&prev)/len(cur)
        daily[i,7]=mask.sum()
    result={}
    for period,(start,end) in PERIODS.items():
        sel=(years>=int(start[:4]))&(years<=int(end[:4]))
        v=daily[sel];ic=v[:,0];valid=ic[np.isfinite(ic)]
        sd=np.std(valid,ddof=1) if len(valid)>1 else np.nan
        result[period]={"ic":avg(ic),"icir":avg(ic)/sd if sd>0 else np.nan,
            "days":len(valid),"p":float(pvalue(pd.Series(ic))),"top_mean":avg(v[:,1]),
            "top_downside":avg(v[:,2]),"top_upside":avg(v[:,3]),"top_cost_adjusted_mean":avg(v[:,4]),
            "rank_persistence":avg(v[:,5]),"top20_membership_turnover":avg(v[:,6]),"paired_rows":int(v[:,7].sum())}
    return result

def holm(p):
    ordered=sorted(p,key=lambda k:(p[k],k))
    running=0.;out={}
    for i,k in enumerate(ordered):
        running=min(1.,max(running,(len(p)-i)*p[k]));out[k]=running
    return out

def run(root,out):
    p=load_market(root)
    e=panel.universe(p,config.PRIMARY)
    turnover=panel.average_turnover(p)
    scale=p.factor.cumprod()
    op=p.open.where(p.traded).div(scale);cl=p.close.where(p.traded).div(scale)
    amount=p.amount.where(p.traded)
    market=np.log(cl.where(cl>0)).diff().where(e).mean(axis=1)
    old=legacy_compute(cl,amount,market,20,research_end="2024-12-31")
    f,components=compute(op,cl,amount,e,old["K02"])
    liq=liquidity_compute(op,cl,amount,e)
    for k in ("K01","K02"):f[k]=old[k].where(e)
    for k in ("L01","L02"):f[k]=liq[k]
    del old,liq,components,amount,scale
    dates=p.sessions[p.sessions.year>=2019]
    years=np.asarray(dates.year)
    if len(np.unique(dates.asi8))!=len(dates) or years.min()!=2019 or years.max()!=2024:
        raise ValueError("Invalid development calendar")
    op=op.loc[dates].to_numpy();cl=cl.loc[dates].to_numpy()
    y=array_labels(op,cl,e.loc[dates].to_numpy(dtype=bool),years,10)
    del op,cl
    q=turnover.loc[dates].to_numpy()
    slip=np.select([q>=10e9,q>=3e9],[.001,.002],default=.003)
    tax=np.full(len(dates),np.nan)
    tax[:-10]=[config.sell_tax(d) for d in dates[10:]]
    cost=(1-slip)*(1-config.COMMISSION-tax[:,None])/((1+slip)*(1+config.COMMISSION))
    cost[~np.isfinite(q)]=np.nan
    picks={k:signals.select(v.loc[dates],e.loc[dates],20) for k,v in f.items()}
    arrays={k:v.loc[dates].to_numpy(dtype=float,copy=True) for k,v in f.items()}
    del f
    for v in (*arrays.values(),y,cost):v.setflags(write=False)
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks={k:pool.submit(diagnostic,v,y,cost,years,picks[k],dates) for k,v in arrays.items()}
        diag={k:job.result() for k,job in tasks.items()}
    del arrays,y,cost,slip,q
    adjusted=holm({k:max(v["p"] if v["days"]>=40 else 1. for v in diag[k].values()) for k in CANDIDATES})
    scenarios={"net":config.PRIMARY,"gross":config.GROSS,"cost_x2":config.PRIMARY.with_(cost_multiplier=2.)}
    portfolio={}
    for k in (*CANDIDATES,*BASELINES):
        portfolio[k]={}
        for period,(a,b) in PERIODS.items():
            portfolio[k][period]={}
            for scenario,settings in scenarios.items():
                result=simulate(p,picks[k],10,a,b,e,turnover,settings,data_end=pd.Timestamp(b),research_end="2024-12-31")
                portfolio[k][period][scenario]=metrics(result)
            print(f"path portfolio {k} {period} complete",flush=True)
    gates={}
    for k in CANDIDATES:
        raw=adjusted[k]<.05 and all(v["days"]>=40 and v["ic"]>0 for v in diag[k].values())
        economic=all(passes(v["net"]) for v in portfolio[k].values())
        gates[k]={"holm_p":adjusted[k],"raw_ic_pass":bool(raw),"economic_pass":bool(economic),"eligible_for_residual":bool(raw and economic)}
    meta=clean({"status":"DEVELOPMENT_ONLY","input_years":list(YEARS),"holdout_read":False,"source_ref":config.MARCAP_REF,"diagnostics":diag,"portfolio":portfolio,"gates":gates,
          "limitations":["Development data already examined; no independent confirmation","Cost-adjusted deciles are proxies, not executable trades","No signed order-flow observations, provisional adjustment and recovery"]})
    out.mkdir(parents=True,exist_ok=True)
    (out/"path_summary.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    compact={"gates":gates,"diagnostics":diag,"net":{k:{period:{m:v["net"][m] for m in ("strategy_cagr_pct","excess_mean_ann_pct","strategy_mdd_pct","excess_p_bootstrap","trades")} for period,v in periods.items()} for k,periods in portfolio.items()},"holdout_read":False}
    print("PATH_SUMMARY "+json.dumps(clean(compact),allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    args=a.parse_args();run(args.data,args.out)
