"""V32 distribution indicators: two fixed models, common evaluation universe."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .expression_v29 import normalize,LEAVES
from .net_indicator_v31 import fit as baseline_fit,predict as baseline_predict
from .distribution_v32 import fit,predict,calibration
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
    daily=np.full((len(years),6),np.nan)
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
        daily[i,5]=avg(b[top]>=.05)
    out={}
    for period,(a,b) in PERIODS.items():
        d=daily[(years>=int(a[:4]))&(years<=int(b[:4]))]
        out[period]={"ic":avg(d[:,0]),"days":int(np.isfinite(d[:,0]).sum()),"p":float(pvalue(pd.Series(d[:,0]))),
                     "gross_top":avg(d[:,1]),"net_top":avg(d[:,2]),"downside":avg(d[:,3]),"coverage":avg(d[:,4]),"upside":avg(d[:,5])}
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
    states=pd.DataFrame({"market5":m.rolling(5,min_periods=5).sum(),"market20":m.rolling(20,min_periods=20).sum(),
        "market_vol20":m.rolling(20,min_periods=20).std(ddof=0),
        "breadth":ret.gt(0).where(ret.notna()&elig).mean(axis=1)-.5})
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
    feature_names=list(LEAVES)+list(states.columns)
    x=np.empty((*ea.shape,len(feature_names)),dtype=np.float64)
    for i,k in enumerate(LEAVES):x[:,:,i]=ranks[k].loc[dates].to_numpy(dtype=float)
    for i,k in enumerate(states.columns,len(LEAVES)):x[:,:,i]=states.loc[dates,k].to_numpy(dtype=float)[:,None]
    del ranks,states
    net=(1+y)*cost-1
    loss=np.where(np.isfinite(y),(y<=-.05).astype(float),np.nan)
    folds=[]
    for train,test in [(["2019-2020"],"2021-2022"),(["2019-2020","2021-2022"],"2023-2024")]:
        tm=dates<=PERIODS[train[-1]][1]
        a,b=PERIODS[test];vm=(dates>=a)&(dates<=b)
        model=fit(x[tm],y[tm],net[tm],ea[tm],method)
        scores,prob=predict(model,x[vm],ea[vm])
        base=baseline_fit(x[tm],net[tm],loss[tm],ea[tm])
        if model["days"]!=base["days"] or model["rows"]!=base["rows"]:
            raise ValueError("Training sample mismatch")
        baseline_scores,_=baseline_predict(base,x[vm])
        common=ea[vm]&np.isfinite(x[vm]).all(axis=-1)
        scores["N03"]=np.where(common,baseline_scores["N03"],np.nan)
        for k,v in scores.items():
            if not np.array_equal(np.isfinite(v),common):raise ValueError("Prediction coverage mismatch: "+k)
        row={"train":train,"test":test,"training_days":model["days"],"training_rows":model["rows"],
             "base_prob":model["base_prob"].tolist(),"base_net":model["base_net"],
             "calibration":calibration(model,prob,scores["N10"],y[vm],net[vm],ea[vm]),"indicators":{}}
        for k,v in scores.items():
            diag=diagnose(v,y[vm],cost[vm],years[vm],ea[vm])[test]
            picks=signals.select(pd.DataFrame(v,index=dates[vm],columns=e.columns),e.loc[dates[vm]],20)
            result=simulate(p,picks,10,a,b,elig,turnover,config.PRIMARY,data_end=pd.Timestamp(b),research_end="2024-12-31")
            met=metrics(result)
            row["indicators"][k]={"diagnostic":diag,"portfolio":met,"economic_pass":passes(met)}
        folds.append(row)
        print(method+" distribution "+test+" complete",flush=True)
    gates={k:all(f["indicators"][k]["economic_pass"] for f in folds) for k in ("N03","N04","N05","N06","N07","N10")}
    report=clean({"status":"DEVELOPMENT_ONLY","method":method,"input_years":list(YEARS),"source_ref":config.MARCAP_REF,"holdout_read":False,
                  "features":feature_names,"folds":folds,"economic_gates":gates})
    out.mkdir(parents=True,exist_ok=True)
    (out/"distribution_summary.json").write_text(json.dumps(report,allow_nan=False,indent=2))
    compact=[{"train":f["train"],"test":f["test"],"training_days":f["training_days"],"training_rows":f["training_rows"],
        "calibration":{k:v for k,v in f["calibration"].items() if k!="bins"},
        "indicators":{k:{"diagnostic":v["diagnostic"],"economic_pass":v["economic_pass"],"portfolio":{m:v["portfolio"][m] for m in ("strategy_cagr_pct","excess_mean_ann_pct","strategy_mdd_pct","excess_p_bootstrap","trades")}} for k,v in f["indicators"].items()}} for f in folds]
    print("DISTRIBUTION_SUMMARY "+json.dumps(clean({"method":method,"folds":compact,"economic_gates":gates,"holdout_read":False}),allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--method",choices=["linear","tree"],required=True)
    args=a.parse_args();run(args.data,args.out,args.method)
