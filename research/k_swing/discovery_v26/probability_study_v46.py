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
from .probability_v46 import HORIZONS,paths,labels,map_grid,describe,gate_probability,failure
from ..indicators_v26 import compute as old_compute
from ..pipeline import panel,config

def run(root,out,h):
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
    signal=e&np.isfinite(x).all(-1)
    pp=paths(cl.loc[dates].to_numpy(float),op.loc[dates].to_numpy(float),
             p.high.where(p.traded).div(scale).loc[dates].to_numpy(float),
             p.low.where(p.traded).div(scale).loc[dates].to_numpy(float),signal,years,h)
    del raw_features,raw,extra,graw,draw,lraw,old,path,ret,m,q,scale,cl,op,p,elig,turnover
    out.mkdir(parents=True,exist_ok=True)
    grid=[]
    for period,(a,b) in PERIODS.items():
        vm=(dates>=a)&(dates<=b)
        cells=map_grid(x[vm],{k:z[vm] for k,z in pp.items()},signal[vm],LEAVES45)
        grid.append(dict(period=period,eligible=int(e[vm].sum()),feature_eligible=int(signal[vm].sum()),cells=cells))
        print("MAP_BLOCK "+json.dumps(clean(dict(horizon=h,period=period,eligible=int(e[vm].sum()),feature_eligible=int(signal[vm].sum()),cells=[{k:v for k,v in z.items() if k!="features"} for z in cells])),allow_nan=False),flush=True)
    (out/"probability_map.json").write_text(json.dumps(clean(dict(horizon=h,grid=grid,holdout_read=False)),allow_nan=False,indent=2))
    endpoints=[("close",.10),("touch",.10)] if h==5 else [("trend",.05)] if h==20 else []
    rows=[]
    for kind,thr in endpoints:
        y,down=labels(pp,kind,thr)
        cohort=signal&prior_trend if kind=="trend" else signal
        min_names=20 if kind=="trend" else 100
        for end,period in [(2020,"2021-2022"),(2022,"2023-2024")]:
            a,b=PERIODS[period];vm=(dates>=a)&(dates<=b)
            tm=prior_mask(years,end,h=20);inner=(years==end)&prior_mask(years,end+1,h=20)
            train=prior_mask(years,end+1,h=20)
            row=dict(endpoint=kind,period=period,models={},formula={})
            it=signal[tm]&np.isfinite(y[tm])
            n_days=sum(np.unique(z[ok]).size>1 for z,ok in zip(y[tm],it) if ok.sum()>=100)
            final=fit_binary(x[train],y[train],signal[train],100)
            scores={"logistic":(predict_binary(final,x[vm],cohort[vm]),True,final["base"]),
                    "volatility":(np.where(cohort[vm],x[vm,:,LEAVES45.index("vol20")],np.nan),False,None)}
            if n_days>=100:
                model,audit=fit_formula(x[tm],y[tm],signal[tm])
                s=predict_formula(model,x[inner],cohort[inner])
                d=describe(s,y[inner],down[inner],cohort[inner],min_names)
                reason=gate_probability(d,audit["nodes"],np.isfinite(s[cohort[inner]]).all())
                audit.update(inner=d,reason=reason,accepted=reason is None)
                if reason is None:
                    sp=predict_formula(model,x[vm],cohort[vm])
                    if np.isfinite(sp[cohort[vm]]).all():scores["formula"]=(sp,False,None)
                    else:audit.update(accepted=False,reason="NONFINITE_OUTER")
                row["formula"]=audit
            else:row["formula"]=dict(accepted=False,reason="INSUFFICIENT_TRAINING",train_days=int(n_days))
            for k,(s,prob,constant) in scores.items():
                d=describe(s,y[vm],down[vm],cohort[vm],min_names,prob=prob,constant=constant)
                row["models"][k]=dict(metrics=d,flags=failure(d))
            rows.append(row)
            (out/"probability_primary.json").write_text(json.dumps(clean(dict(horizon=h,rows=rows,holdout_read=False)),allow_nan=False,indent=2))
            short={**row,"formula":{k:v for k,v in row["formula"].items() if k!="generations"}}
            print("PROBABILITY_PRIMARY "+json.dumps(clean(dict(horizon=h,**short,holdout_read=False)),allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--horizon",type=int,choices=HORIZONS,required=True)
    args=a.parse_args();run(args.data,args.out,args.horizon)
