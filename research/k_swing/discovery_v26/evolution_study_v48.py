"""V48 probability evolution: frozen direct and conditional symbolic candidates."""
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
from .evolution_v48 import magnitude_mask,fit_conditional,conditional_score,paired_days,compare,gate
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
    magnitude=x[...,LEAVES45.index("vol20")]+x[...,LEAVES45.index("range")]
    vol=x[...,LEAVES45.index("vol20")]
    baseline=-vol if kind=="trend" else magnitude
    directional=y if kind=="trend" else exclusive(y,down)
    direction_mask=cohort if kind=="trend" else magnitude_mask(magnitude,signal)
    report=dict(endpoint=kind,folds=[],holdout_read=False)
    for end,period in [(2020,"2021-2022"),(2022,"2023-2024")]:
        a,b=PERIODS[period];vm=(dates>=a)&(dates<=b)
        tm=prior_mask(years,end,h=20);inner=(years==end)&prior_mask(years,end+1,h=20)
        train=prior_mask(years,end+1,h=20)
        row=dict(period=period,audits={},models={})
        mask=cohort[inner]
        bs=np.where(mask,baseline[inner],np.nan)
        base_daily,base_counts=paired_days(bs,y[inner],down[inner],mask,min_names)
        row["inner_baseline"]=dict(metrics=describe(bs,y[inner],down[inner],mask,min_names),counts=base_counts)
        mask=cohort[vm]
        base_score=np.where(mask,baseline[vm],np.nan)
        base_outer,base_counts=paired_days(base_score,y[vm],down[vm],mask,min_names)
        logistic=fit_binary(x[train],y[train],signal[train],100)
        scores={"volatility":(np.where(mask,vol[vm],np.nan),False,None),
                "range_vol":(np.where(mask,magnitude[vm],np.nan),False,None),
                "logistic":(predict_binary(logistic,x[vm],mask),True,logistic["base"])}
        if kind=="trend":scores["negative_volatility"]=(base_score,False,None)
        for route in ("direct","conditional"):
            if route=="direct":
                it=signal[tm]&np.isfinite(y[tm])
                n_days=sum(np.unique(z[ok]).size>1 for z,ok in zip(y[tm],it) if ok.sum()>=100)
                if n_days<100:
                    row["audits"][route]=dict(accepted=False,reason="INSUFFICIENT_TRAINING",sample_days=int(n_days));continue
                model,audit=fit_formula(x[tm],y[tm],signal[tm])
            else:
                model,audit=fit_conditional(x[tm],directional[tm],direction_mask[tm],LEAVES45)
                if model is None:
                    row["audits"][route]=dict(accepted=False,**audit);continue
            raw=predict_formula(model,x[inner],cohort[inner])
            finite=np.isfinite(raw[cohort[inner]]).all()
            cond=(route=="conditional" and kind!="trend")
            s=conditional_score(magnitude[inner],raw,cohort[inner]) if cond else raw
            d=describe(s,y[inner],down[inner],cohort[inner],min_names)
            daily,counts=paired_days(s,y[inner],down[inner],cohort[inner],min_names)
            paired=compare(daily,base_daily)
            reason=gate(d,audit["nodes"],finite,paired,conditional=cond)
            match,_=matched_uplift(s,y[inner],down[inner],cohort[inner],vol[inner],turn[inner],min_names)
            audit.update(inner=d,inner_matched=match,inner_counts=counts,paired=paired,accepted=reason is None,reason=reason,
                eligible_dates=int((cohort[inner].sum(1)>=min_names).sum()),scored_dates=int(((cohort[inner]&np.isfinite(s)).sum(1)>=min_names).sum()))
            if reason is None:
                raw=predict_formula(model,x[vm],mask)
                if np.isfinite(raw[mask]).all():
                    sp=conditional_score(magnitude[vm],raw,mask) if cond else raw
                    scores[route]=(sp,False,None)
                else:audit.update(accepted=False,reason="NONFINITE_OUTER")
            row["audits"][route]=audit
        for k,(s,prob,constant) in scores.items():
            d=describe(s,y[vm],down[vm],mask,min_names,prob=prob,constant=constant)
            daily,counts=paired_days(s,y[vm],down[vm],mask,min_names)
            match,_=matched_uplift(s,y[vm],down[vm],mask,vol[vm],turn[vm],min_names)
            row["models"][k]=dict(metrics=d,matched=match,counts=counts,paired=compare(daily,base_outer),flags=failure(d),
                eligible_dates=int((mask.sum(1)>=min_names).sum()),scored_dates=int(((mask&np.isfinite(s)).sum(1)>=min_names).sum()))
        report["folds"].append(row)
        (out/"evolution_summary.json").write_text(json.dumps(clean(report),allow_nan=False,indent=2))
        short={**row,"audits":{k:{j:v for j,v in a.items() if j!="generations"} for k,a in row["audits"].items()}}
        print("EVOLUTION_SUMMARY "+json.dumps(clean(dict(endpoint=kind,**short,holdout_read=False)),allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--endpoint",choices=["close","touch","trend"],required=True)
    args=a.parse_args();run(args.data,args.out,args.endpoint)
