"""V49 joint occurrence probability study."""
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
from .commonality_v47 import exclusive,matched_uplift
from .evolution_v48 import paired_days,compare
from .joint_v49 import encode,expand,PAIRS,prevalence,fit_multi,predict_multi,fit_factor,predict_factor,scores,calibration,audit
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
    z=encode(y,down);both=kind=="touch"
    magnitude=x[...,LEAVES45.index("vol20")]+x[...,LEAVES45.index("range")]
    report=dict(endpoint=kind,folds=[],holdout_read=False)
    tests={}
    for end,period in [(2020,"2021-2022"),(2022,"2023-2024")]:
        a,b=PERIODS[period];vm=(dates>=a)&(dates<=b)
        train=prior_mask(years,end+1,h=20)
        mask=cohort[vm];yt=y[vm];dt=down[vm];zt=z[vm]
        row=dict(period=period,models={},calibration={},training={},abstained={})
        base_score=np.where(mask,magnitude[vm],np.nan)
        base_daily,_=paired_days(base_score,yt,dt,mask,min_names)
        xt=x[train];xe=x[vm];et=signal[train];zz=z[train]
        base=prevalence(xt,zz,et)
        row["training_prevalence"]=base.tolist()
        def evaluate(name,s,prob=False,constant=None,registered=False):
            if not np.array_equal(np.isfinite(s),mask):raise ValueError("Prediction coverage mismatch")
            d=describe(s,yt,dt,mask,min_names,prob=prob,constant=constant)
            daily,counts=paired_days(s,yt,dt,mask,min_names)
            matched,_=matched_uplift(s,yt,dt,mask,vol[vm],turn[vm],min_names)
            paired=compare(daily,base_daily)
            if registered:
                for key,v in paired.items():tests[period+":"+name+":"+key]=v["p"]
            row["models"][name]=dict(metrics=d,counts=counts,paired=paired,matched=matched,flags=failure(d))
        evaluate("range_vol",base_score)
        binary=fit_binary(xt,y[train],et,100)
        evaluate("binary",predict_binary(binary,xe,mask),True,binary["base"])
        for variant in ("20","28"):
            at=xt if variant=="20" else expand(xt,LEAVES45)
            ae=xe if variant=="20" else expand(xe,LEAVES45)
            for family in ("multi","factor"):
                name=family+variant
                for k in ("U","D","E","X"):
                    for metric in ("up","exclusive"):tests[period+":"+name+":"+k+":"+metric]=1.
                try:
                    if family=="multi":
                        model=fit_multi(at,zz,et,both)
                        p= predict_multi(model,ae,mask)
                        row["training"][name]=audit(model)
                    else:
                        model=fit_factor(at,zz,et,both)
                        p=predict_factor(model,ae,mask)
                        row["training"][name]={k:audit(m) for k,m in model.items()}
                except ValueError as exc:
                    row["abstained"][name]=str(exc);continue
                if not np.isfinite(p[mask]).all() or not np.allclose(p[mask].sum(-1),1) or np.any(p[mask]<0):raise ValueError("Invalid joint probability")
                row["calibration"][name]=calibration(p,zt,mask,base,min_names)
                for k,s in scores(p).items():
                    evaluate(name+":"+k,s,k=="U",base[1]+base[3],registered=True)
            del at,ae
        report["folds"].append(row)
        print(kind+" "+period+" complete",flush=True)
    hp=holm(tests)
    for row in report["folds"]:
        for name,m in row["models"].items():
            for k,v in m["paired"].items():
                key=row["period"]+":"+name+":"+k
                if key in hp:v["holm"]=hp[key]
    (out/"joint_summary.json").write_text(json.dumps(clean(report),allow_nan=False,indent=2))
    for row in report["folds"]:
        compact={k:v for k,v in row.items() if k!="training"}
        print("JOINT_SUMMARY "+json.dumps(clean(dict(endpoint=kind,**compact,holdout_read=False)),allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--endpoint",choices=["close","touch","trend"],required=True)
    args=a.parse_args();run(args.data,args.out,args.endpoint)
