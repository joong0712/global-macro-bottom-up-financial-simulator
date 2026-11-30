"""Finite rank-based symbolic pilot. All data confined to development."""
import argparse,json
from pathlib import Path
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from .expanded_study import load_market,PERIODS,YEARS,metrics,passes,clean
from .path_v28 import compute
from .liquidity_study import diagnostic,holm
from .market_patterns import array_labels
from .causal_backtest import run as simulate
from ..indicators_v26 import compute as old_compute
from ..pipeline import panel,config,signals

NAMES=tuple(f"P{i:02d}" for i in range(1,7))

def expressions(ranks):
    for name in NAMES:yield name,ranks[name]
    for a,b in combinations(NAMES,2):
        yield f"mean({a},{b})",(ranks[a]+ranks[b])/2
        yield f"mul({a},{b})",ranks[a]*ranks[b]

def select(history,blocks):
    allowed=[]
    for name,results in history.items():
        values=[results[b] for b in blocks]
        if all(v["days"]>=40 and np.isfinite(v["ic"]) and v["ic"]>0 and np.isfinite(v["top_cost_adjusted_mean"]) and v["top_cost_adjusted_mean"]>0 for v in values):
            allowed.append((float(np.mean([v["top_cost_adjusted_mean"] for v in values])),name))
    return sorted(allowed,key=lambda a:(-a[0],a[1]))[0][1] if allowed else None

def run(root,out):
    p=load_market(root)
    e=panel.universe(p,config.PRIMARY);turnover=panel.average_turnover(p)
    scale=p.factor.cumprod()
    op=p.open.where(p.traded).div(scale);cl=p.close.where(p.traded).div(scale)
    q=p.amount.where(p.traded)
    m=np.log(cl.where(cl>0)).diff().where(e).mean(axis=1)
    old=old_compute(cl,q,m,20,research_end="2024-12-31")
    scores,_=compute(op,cl,q,e,old["K02"])
    del old,q,scale
    dates=p.sessions[p.sessions.year>=2019]
    years=np.asarray(dates.year)
    if not len(years) or years.min()!=2019 or years.max()!=2024:raise ValueError("Unexpected development dates")
    elig=e.loc[dates]
    y=array_labels(op.loc[dates].to_numpy(),cl.loc[dates].to_numpy(),elig.to_numpy(dtype=bool),years,10)
    del op,cl
    q=turnover.loc[dates].to_numpy()
    slip=np.select([q>=10e9,q>=3e9],[.001,.002],default=.003)
    tax=np.full(len(dates),np.nan)
    tax[:-10]=[config.sell_tax(d) for d in dates[10:]]
    cost=(1-slip)*(1-config.COMMISSION-tax[:,None])/((1+slip)*(1+config.COMMISSION))
    cost[~np.isfinite(q)]=np.nan
    del q,slip
    ranks={k:scores[k].loc[dates].rank(axis=1,pct=True).to_numpy(dtype=float) for k in NAMES}
    del scores
    for arr in (*ranks.values(),y,cost):arr.setflags(write=False)
    def evaluate(name,x):
        frame=pd.DataFrame(x,index=dates,columns=elig.columns)
        picks=signals.select(frame,elig,20)
        return name,diagnostic(x,y,cost,years,picks,dates)
    # Bounded batches avoid retaining 36 dense panels.
    history={}
    batch=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for name,x in expressions(ranks):
            batch.append((name,x))
            if len(batch)==2:
                for k,v in pool.map(lambda a:evaluate(*a),batch):history[k]=v
                batch.clear()
    if batch:
        for a in batch:
            k,v=evaluate(*a);history[k]=v
    if len(history)!=36:raise ValueError("Expression count drift")
    adjusted=holm({k:max(v["p"] if v["days"]>=40 else 1. for v in periods.values()) for k,periods in history.items()})
    chosen=[]
    for train,test in [(["2019-2020"],"2021-2022"),(["2019-2020","2021-2022"],"2023-2024")]:
        name=select(history,train)
        row={"train":train,"test":test,"expression":name}
        if name:
            x=next(x for k,x in expressions(ranks) if k==name)
            picks=signals.select(pd.DataFrame(x,index=dates,columns=elig.columns),elig,20)
            a,b=PERIODS[test]
            result=simulate(p,picks,10,a,b,e,turnover,config.PRIMARY,data_end=pd.Timestamp(b),research_end="2024-12-31")
            row.update(test_diagnostic=history[name][test],portfolio=metrics(result))
            row["economic_pass"]=passes(row["portfolio"])
        else:row["status"]="ABSTAIN"
        chosen.append(row)
    report=clean({"status":"DEVELOPMENT_ONLY","expressions":36,"diagnostics":history,"holm_descriptive":adjusted,"chronological_selection":chosen,"holdout_read":False})
    out.mkdir(parents=True,exist_ok=True)
    (out/"symbolic_summary.json").write_text(json.dumps(report,allow_nan=False,indent=2))
    print("SYMBOLIC_SUMMARY "+json.dumps(clean({"expressions":36,"chronological_selection":chosen,"holdout_read":False}),allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    args=a.parse_args();run(args.data,args.out)
