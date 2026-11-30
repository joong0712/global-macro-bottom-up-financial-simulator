"""V410 frozen joint probability calibration."""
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
from .calibration_v410 import fit_calibrator,apply_calibrator,reference,reliability,top_gap,losses,loss_summary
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
    report=dict(endpoint=kind,folds=[],holdout_read=False)
    tests={}
    for end,period in [(2020,"2021-2022"),(2022,"2023-2024")]:
        a,b=PERIODS[period];vm=(dates>=a)&(dates<=b)
        train=prior_mask(years,end,h=20)
        cm=(years==end)&prior_mask(years,end+1,h=20)
        xt=x[train];xc=x[cm];xe=x[vm]
        et=signal[train];ec=cohort[cm];ee=cohort[vm]
        zt=z[train];zc=z[cm];ze=z[vm]
        base=reference(zt,cohort[train],min_names);calbase=reference(zc,ec,min_names)
        row=dict(period=period,base_prevalence=base.tolist() if base is not None else None,calibration_prevalence=calbase.tolist() if calbase is not None else None,models={},abstained={})
        if base is None or calbase is None:
            row["abstained"]["all"]="MISSING_REFERENCE";report["folds"].append(row)
            for family in ("multi","factor"):
                for variant in ("temperature","offset"):tests[period+":"+family+":"+variant]=1.
            continue
        for family in ("multi","factor"):
            for variant in ("temperature","offset"):tests[period+":"+family+":"+variant]=1.
            try:
                fit,predict=(fit_multi,predict_multi) if family=="multi" else (fit_factor,predict_factor)
                model=fit(xt,zt,et,both)
                pc=predict(model,xc,ec);pe=predict(model,xe,ee)
            except ValueError as exc:
                row["abstained"][family]=str(exc);continue
            base_loss=losses(pe,ze,ee,min_names)
            for variant in ("identity","temperature","offset"):
                name=family+":"+variant
                if variant=="identity":theta=None;info={}
                else:
                    theta,info=fit_calibrator(pc,zc,ec,both,variant,min_names)
                    if theta is None:
                        row["abstained"][name]=info;continue
                p=apply_calibrator(pe,ee,both,theta)
                if not np.isfinite(p[ee]).all() or not np.allclose(p[ee].sum(-1),1) or np.any(p[ee]<0):raise ValueError("Invalid calibrated probabilities")
                l=losses(p,ze,ee,min_names);delta=l[:,0]-base_loss[:,0]
                good=np.isfinite(delta)
                paired=dict(days=int(good.sum()),delta=float(delta[good].mean()) if good.any() else None,p=p_two(delta))
                if variant!="identity":tests[period+":"+name]=paired["p"]
                s=scores(p);up=s["U"];dn=p[...,2]+p[...,3];only=s["X"]
                exclusive_y=np.where((ze==1)|(ze==2),(ze==1).astype(float),np.nan)
                only_y=np.where(np.isfinite(ze),(ze==1).astype(float),np.nan)
                ref=calibration(p,ze,ee,base,min_names)
                row["models"][name]=dict(parameters=info,loss=loss_summary(l),paired=paired,reference=ref,
                  reliability={"up":reliability(up,y[vm],ee,min_names),"down":reliability(dn,down[vm],ee,min_names),
                     "up_only":reliability(only,only_y,ee,min_names),"direction":reliability(s["D"],exclusive_y,ee,20)},
                  top_gap={"up":top_gap(up,y[vm],ee,min_names),"up_only":top_gap(only,only_y,ee,min_names)},
                  ranking={"up":describe(up,y[vm],down[vm],ee,min_names,prob=True,constant=base[1]+base[3]),
                     "up_only":describe(only,only_y,down[vm],ee,min_names,prob=True,constant=base[1])})
        report["folds"].append(row)
        print(kind+" "+period+" complete",flush=True)
    hp=holm(tests)
    for row in report["folds"]:
        for name,m in row["models"].items():
            key=row["period"]+":"+name
            if key in hp:m["paired"]["holm"]=hp[key]
    (out/"calibration_summary.json").write_text(json.dumps(clean(report),allow_nan=False,indent=2))
    for row in report["folds"]:
        short={**row,"models":{k:{**m,"reliability":{j:{a:b for a,b in v.items() if a!="bins"} for j,v in m["reliability"].items()},"ranking":{j:{"top5":v["top"]["0.05"],"auc":v.get("auc"),"ap":v.get("average_precision")} for j,v in m["ranking"].items()}} for k,m in row["models"].items()}}
        print("CALIBRATION_SUMMARY "+json.dumps(clean(dict(endpoint=kind,**short,holdout_read=False)),allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--endpoint",choices=["close","touch","trend"],required=True)
    args=a.parse_args();run(args.data,args.out,args.endpoint)
