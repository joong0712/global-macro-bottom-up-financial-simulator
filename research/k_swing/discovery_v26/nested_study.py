"""V30 chronological nested search, aggregate only."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .expression_v29 import normalize
from .nested_v30 import search,evaluate
from .expanded_study import load_market,PERIODS,YEARS,metrics,passes,clean
from .path_v28 import compute,residual
from .predictive import pvalue
from .liquidity_study import avg,holm
from .candidate_study import rank_ic
from .market_patterns import array_labels
from .causal_backtest import run as simulate
from ..indicators_v26 import compute as old_compute
from ..pipeline import panel,config,signals

def diagnose(x,y,cost,years,eligible):
    daily=np.full((len(years),5),np.nan)
    denom=(eligible&np.isfinite(y)).sum(axis=1)
    for i in range(len(years)):
        mask=eligible[i]&np.isfinite(x[i])&np.isfinite(y[i])
        n=int(mask.sum())
        daily[i,4]=n/denom[i] if denom[i] else np.nan
        if n<100:continue
        a=x[i,mask];b=y[i,mask];c=cost[i,mask]
        if np.unique(a).size<2:continue
        daily[i,0]=rank_ic(a,b)
        top=rankdata(a)/n>.9
        if not top.any():continue
        daily[i,1]=avg(b[top])
        if np.isfinite(c[top]).all():daily[i,2]=avg((1+b[top])*c[top]-1)
        daily[i,3]=avg(b[top]<=-.05)
    out={}
    for period,(a,b) in PERIODS.items():
        d=daily[(years>=int(a[:4]))&(years<=int(b[:4]))]
        out[period]={"ic":avg(d[:,0]),"days":int(np.isfinite(d[:,0]).sum()),"p":float(pvalue(pd.Series(d[:,0]))),
                     "gross_top":avg(d[:,1]),"net_top":avg(d[:,2]),"downside":avg(d[:,3]),"coverage":avg(d[:,4])}
    return out

def run(root,out,method):
    p=load_market(root);elig=panel.universe(p,config.PRIMARY);turnover=panel.average_turnover(p)
    scale=p.factor.cumprod()
    op=p.open.where(p.traded).div(scale);cl=p.close.where(p.traded).div(scale)
    q=p.amount.where(p.traded & p.amount.gt(0))
    ret=np.log(cl.where(cl>0)).diff();m=ret.where(elig).mean(axis=1)
    old=old_compute(cl,q,m,20,research_end="2024-12-31")
    path,_=compute(op,cl,q,elig,old["K02"])
    raw={"ret":ret,"gap":np.log(op.where(op>0)/cl.shift(1).where(cl.shift(1)>0)),
         "intraday":np.log(cl.where(cl>0)/op.where(op>0)),
         "shock":np.log(q/q.shift(1).rolling(20,min_periods=20).median()),
         "range":np.log(p.high.where(p.traded&p.high.gt(0))/p.low.where(p.traded&p.low.gt(0))),
         "vol20":ret.rolling(20,min_periods=20).std(ddof=0),"resid":residual(ret,m),
         "K02":old["K02"],**{k:path[k] for k in ("P02","P03","P04","P06")}}
    ranks=normalize(raw,elig)
    del raw,old,path,q,scale,ret,m
    dates=p.sessions[p.sessions.year>=2019];years=np.asarray(dates.year)
    if not len(years) or years.min()!=2019 or years.max()!=2024:raise ValueError("Unexpected calendar")
    e=elig.loc[dates];ea=e.to_numpy(dtype=bool)
    y=array_labels(op.loc[dates].to_numpy(),cl.loc[dates].to_numpy(),ea,years,10)
    del op,cl
    q=turnover.loc[dates].to_numpy()
    slip=np.select([q>=10e9,q>=3e9],[.001,.002],default=.003)
    tax=np.full(len(dates),np.nan);tax[:-10]=[config.sell_tax(d) for d in dates[10:]]
    cost=(1-slip)*(1-config.COMMISSION-tax[:,None])/((1+slip)*(1+config.COMMISSION))
    cost[~np.isfinite(q)]=np.nan
    del q,slip
    folds=[]
    for index,(train,test) in enumerate([(["2019-2020"],"2021-2022"),(["2019-2020","2021-2022"],"2023-2024")]):
        end=PERIODS[train[-1]][1]
        mask=dates<=end
        train_dates=dates[mask]
        train_elig=elig.loc[:end]
        train_ranks={k:v.loc[:end] for k,v in ranks.items()}
        ty=y[mask].copy();tc=cost[mask].copy();te=ea[mask].copy();tt=years[mask].copy()
        def score(tree):
            x=evaluate(tree,train_ranks,train_elig).loc[train_dates].to_numpy(dtype=float)
            d=diagnose(x,ty,tc,tt,te)
            return {k:d[k] for k in train}
        trees,history,gens,name,frontier=search(method,20261130+index,train,score)
        row={"train":train,"test":test,"expression":name,"pareto_frontier":frontier,
             "trials":{k:{"nodes":t.nodes,"depth":t.depth,"generation":gens[k],"train_metrics":history[k]} for k,t in trees.items()}}
        if name is None:row["status"]="ABSTAIN"
        else:
            a,b=PERIODS[test]
            selected=evaluate(trees[name],ranks,elig)
            m=(dates>=a)&(dates<=b)
            row["test_diagnostic"]=diagnose(selected.loc[dates[m]].to_numpy(dtype=float),y[m],cost[m],years[m],ea[m])[test]
            picks=signals.select(selected.loc[dates[m]],e.loc[dates[m]],20)
            result=simulate(p,picks,10,a,b,elig,turnover,config.PRIMARY,data_end=pd.Timestamp(b),research_end="2024-12-31")
            row["portfolio"]=metrics(result)
            row["economic_pass"]=passes(row["portfolio"])
        folds.append(row)
        print(f"{method} fold {index+1}: 64 expressions complete",flush=True)
    report=clean({"method":method,"status":"DEVELOPMENT_ONLY","input_years":list(YEARS),"source_ref":config.MARCAP_REF,"holdout_read":False,"evaluations":128,"folds":folds})
    out.mkdir(parents=True,exist_ok=True)
    (out/"nested_summary.json").write_text(json.dumps(report,allow_nan=False,indent=2))
    compact=[{k:v for k,v in row.items() if k!="trials"} for row in folds]
    print("NESTED_SUMMARY "+json.dumps(clean({"method":method,"evaluations":128,"folds":compact,"holdout_read":False}),allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--method",choices=["random","gp"],required=True)
    args=a.parse_args();run(args.data,args.out,args.method)
