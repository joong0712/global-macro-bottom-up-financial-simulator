"""V46 probability-only event discovery; no execution or cost model."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from .expanded_study import load_market,PERIODS,clean
from .path_v28 import compute,residual
from .residual_v36 import features,prior_mask
from .direction_path_v41 import signed_features,fit_binary,predict_binary
from .stage_v43 import stage_features
from .formula_v45 import LEAVES45,fit_formula,predict_formula
from .probability_v46 import paths,labels,describe,failure
from .commonality_v47 import exclusive,contrast_series,select_terms,composite,matched_uplift,paired_precision
from .winner_v39 import p_two
from .liquidity_study import holm
from ..indicators_v26 import compute as old_compute
from ..pipeline import panel,config

def run(root,out,kind):
    h=20 if kind=='trend' else 5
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
    extra=features(op,p.high.where(p.traded).div(scale),p.low.where(p.traded).div(scale),cl,q,ret,
                   raw["gap"],raw["intraday"],raw["shock"],raw["resid"])
    graw={"G01":ret.rolling(5,min_periods=5).sum(),"G02":ret.rolling(20,min_periods=20).sum(),
          "G03":ret.rolling(20,min_periods=20).sum()/ret.abs().rolling(20,min_periods=20).sum().where(lambda z:z>0),
          "G04":np.log(cl/p.high.where(p.traded).div(scale).rolling(20,min_periods=20).max()),
          "G05":np.log(q.rolling(5,min_periods=5).median()/q.rolling(20,min_periods=20).median()),
          "G06":np.log(ret.rolling(5,min_periods=5).std(ddof=0)/ret.rolling(20,min_periods=20).std(ddof=0).where(lambda z:z>0))}
    graw={k:v.replace([np.inf,-np.inf],np.nan) for k,v in graw.items()}
    draw=signed_features(ret,raw["shock"],q,cl,p.high.where(p.traded).div(scale),p.low.where(p.traded).div(scale),raw["resid"])
    lraw=stage_features(ret,cl,p.high.where(p.traded).div(scale),p.low.where(p.traded).div(scale),q)
    dates=p.sessions[p.sessions.year>=2019];years=np.asarray(dates.year)
    if not len(years) or years.min()!=2019 or years.max()!=2024:raise ValueError("Unexpected calendar")
    e=elig.loc[dates].to_numpy(bool)
    raw_features={**raw,**extra,**graw,**draw,**lraw}
    x=np.stack([(raw_features[k].where(elig).rank(axis=1,pct=True)-.5).loc[dates].to_numpy(dtype=np.float32) for k in LEAVES45],axis=-1)
    prior_trend=((graw["G02"]>=np.log(1.05))&(graw["G03"]>=.3)).loc[dates].to_numpy(bool)
    turn=(turnover.where(elig).rank(axis=1,pct=True)-.5).loc[dates].to_numpy(dtype=np.float32)
    vol=x[...,LEAVES45.index('vol20')]
    signal=e&np.isfinite(x).all(-1)&np.isfinite(turn)
    pp=paths(cl.loc[dates].to_numpy(float),op.loc[dates].to_numpy(float),
             p.high.where(p.traded).div(scale).loc[dates].to_numpy(float),
             p.low.where(p.traded).div(scale).loc[dates].to_numpy(float),signal,years,h)
    del raw_features,raw,extra,graw,draw,lraw,old,path,ret,m,q,scale,cl,op,p,elig,turnover
    out.mkdir(parents=True,exist_ok=True)
    y,down=labels(pp,kind,.05 if kind=="trend" else .10)
    cohort=signal&prior_trend if kind=="trend" else signal
    min_names=20 if kind=="trend" else 100
    min_class=1 if kind=="trend" else 5
    direction=y if kind=="trend" else exclusive(y,down)
    comparisons={"up_vs_all":y}
    if kind!="trend":comparisons["up_only_vs_down_only"]=direction
    desc=[];counts=[];pv={}
    for period,(a,b) in PERIODS.items():
        vm=(dates>=a)&(dates<=b)
        ok=cohort[vm]&np.isfinite(y[vm])&np.isfinite(down[vm])
        u=y[vm]==1;d=down[vm]==1
        counts.append(dict(period=period,signal=int(cohort[vm].sum()),observed=int(ok.sum()),up_only=int((ok&u&~d).sum()),down_only=int((ok&~u&d).sum()),both=int((ok&u&d).sum()),neither=int((ok&~u&~d).sum())))
        for label,z in comparisons.items():
            ef,raw,n=contrast_series(x[vm],z[vm],cohort[vm],vol[vm],turn[vm],min_names,min_class)
            for j,k in enumerate(LEAVES45):
                if k=="vol20":continue
                key=f"{period}:{label}:{k}";pv[key]=p_two(ef[:,j])
                good=np.isfinite(ef[:,j]);rg=np.isfinite(raw[:,j])
                desc.append(dict(period=period,comparison=label,feature=k,effect=float(ef[good,j].mean()) if good.any() else None,days=int(good.sum()),matched_rows=int(n[good].sum()),raw_diff=float(raw[rg,j].mean()) if rg.any() else None,p=pv[key]))
    hp=holm(pv)
    for z in desc:z["holm"]=hp[f'{z["period"]}:{z["comparison"]}:{z["feature"]}']
    report=dict(endpoint=kind,counts=counts,contrasts=desc,folds=[],holdout_read=False)
    (out/"commonality_descriptive.json").write_text(json.dumps(clean(report),allow_nan=False,indent=2))
    print("COMMONALITY_DESCRIPTIVE "+json.dumps(clean(report),allow_nan=False),flush=True)
    tests={}
    for end,period in [(2020,"2021-2022"),(2022,"2023-2024")]:
        a,b=PERIODS[period];vm=(dates>=a)&(dates<=b);train=prior_mask(years,end+1,h=20)
        ef,_,_=contrast_series(x[train],direction[train],signal[train],vol[train],turn[train],100,5)
        terms=select_terms(ef,LEAVES45)
        v=vol[vm];mask=cohort[vm]
        scores={"volatility":np.where(mask,v,np.nan),"range_vol":np.where(mask,v+x[vm,:,LEAVES45.index("range")],np.nan)}
        if terms:
            scores["direction"],scores["mixed"]=composite(x[vm],mask,LEAVES45,terms)
        row=dict(period=period,terms=terms,models={})
        for k,s in scores.items():
            d=describe(s,y[vm],down[vm],mask,min_names)
            match,daily=matched_uplift(s,y[vm],down[vm],mask,v,turn[vm],min_names)
            if k=="volatility":base=daily
            tests[period+":"+k]=match["p"]
            row["models"][k]=dict(metrics=d,matched=match,vs_volatility=paired_precision(daily,base),flags=failure(d))
        for k in ("direction","mixed"):
            tests.setdefault(period+":"+k,1.)
        report["folds"].append(row)
    hp=holm(tests)
    for f in report["folds"]:
        for k,m in f["models"].items():m["matched"]["holm"]=hp[f["period"]+":"+k]
    (out/"commonality_summary.json").write_text(json.dumps(clean(report),allow_nan=False,indent=2))
    print("COMMONALITY_SUMMARY "+json.dumps(clean(dict(endpoint=kind,folds=report["folds"],holdout_read=False)),allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--endpoint",choices=["close","touch","trend"],required=True)
    args=a.parse_args();run(args.data,args.out,args.endpoint)
