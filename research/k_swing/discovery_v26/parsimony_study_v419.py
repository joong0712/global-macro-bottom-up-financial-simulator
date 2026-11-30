"""V419 parsimony and teacher distillation."""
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
from .parsimony_v419 import distill,predict_distill,noninferiority
from .path_asymmetry_v418 import path_features,diagnose as path_diagnose,fit_exclusive,fit_dual,predict_dual
from .direction_policy_v417 import rank_score,fit_direction,direction_predict,daily_events,policy_search,rule_direction
from .composite_v416 import score_inputs,screen,fit_composite,apply_composite
from .capital_v415 import load_capital,capital_features,availability,prepare_optional,repair,predict_repair
from .pattern_v413 import fit_medians,features as pattern_features,fit_centroids,assign,fit_experts,predict_experts,blend,daily_precision,select_weight,fit_high,apply_high,subtype_counts
from .specialists_v412 import add_changes,split,contrasts,fit_expert,combine,swaps
from .repair_v411 import weak_features,diagnose,choose,fit_offset,apply_offset,daily_brier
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
    wr=weak_features(ret,op,cl,p.high.where(p.traded).div(scale),p.low.where(p.traded).div(scale),q,m,raw["shock"])
    wn=list(wr)
    w=np.stack([(wr[k].where(elig).rank(axis=1,pct=True)-.5).loc[dates].to_numpy(dtype=np.float32) for k in wn],axis=-1)
    market20=m.rolling(20,min_periods=20).sum().loc[dates].to_numpy()
    marketvol=m.rolling(20,min_periods=20).std(ddof=0).loc[dates].to_numpy()
    del wr,raw_features,raw,extra,graw,draw,lraw,old,path,ret,m,q,scale,cl,op,p,elig,turnover
    out.mkdir(parents=True,exist_ok=True)
    y,down=labels(pp,kind,.05 if kind=="trend" else .10)
    cohort=signal&prior_trend if kind=="trend" else signal
    min_names=20 if kind=="trend" else 100
    w=w[...,[wn.index(k) for k in ("W01","W05","W07")]]
    names=list(LEAVES45)+["W01","W05","W07","missing_W01","missing_W05","missing_W07"]
    mag=-vol if kind=="trend" else vol+x[...,LEAVES45.index("range")]
    highsets={"drop01":[1,2],"drop05":[0,2],"drop07":[0,1],"only05":[1]}
    reduced={"direct3":["range","vol20","W05"],"direct5":["range","vol20","W01","W05","W07"],"direct8":["range","vol20","W01","W05","W07","L01","L10","G03"]}
    families={"high":list(highsets),"bounded":list(reduced)+["distill3","distill6","distill9"]}
    report=dict(endpoint=kind,holdout_read=False,folds=[],shared_signal_features=list(LEAVES45))
    tests={}
    event_names=("up","down","up_only","down_only","both","neither","exclusive_up_share")
    for end,period in [(2020,"2021-2022"),(2022,"2023-2024")]:
        a,b=PERIODS[period];vm=(dates>=a)&(dates<=b)
        train=prior_mask(years,end,h=20);cm=(years==end)&prior_mask(years,end+1,h=20)
        et=signal[train];ec=cohort[cm];ee=cohort[vm]
        yc=y[cm];ye=y[vm];dc=down[cm];de=down[vm]
        row=dict(period=period,models={},formulas={},abstained={},outer_signal=int(ee.sum()))
        report["folds"].append(row)
        for family,variants in families.items():
            for k in variants:
                for metric in ("precision","brier","down_only"):tests[f"{period}:{family}:{k}:{metric}"]=1.
        xx=mag[...,None];base=fit_binary(xx[train],y[train],et,100)
        pc=predict_binary(base,xx[cm],ec);pe=predict_binary(base,xx[vm],ee)
        row["formulas"]["magnitude"]=audit(base)
        pred={"magnitude":pe}
        med=fit_medians(w[train],et);row["medians"]=med.tolist()
        xt=pattern_features(x[train],w[train],med);xc=pattern_features(x[cm],w[cm],med);xe=pattern_features(x[vm],w[vm],med)
        hi,_=split(pe,ee,min_names)
        beta,info=fit_high(pc,yc,xc[...,20:],ec,min_names)
        row["formulas"]["high"]=info
        if beta is not None:pred["high"]=apply_high(pe,xe[...,20:],ee,hi,beta)
        else:row["abstained"]["high"]="INSUFFICIENT_FIT"
        for k,ids in highsets.items():
            ii=ids+[j+3 for j in ids]
            beta,info=fit_high(pc,yc,xc[...,20:][...,ii],ec,min_names)
            row["formulas"][k]={**info,"terms":[names[20+j] for j in ii],"correction_inputs":len(ii),"fitted_parameters":len(ii)+1}
            if beta is not None:pred[k]=apply_high(pe,xe[...,20:][...,ii],ee,hi,beta)
            else:row["abstained"][k]="INSUFFICIENT_FIT"
        try:
            c,info=fit_centroids(xt,y[train],et)
            gt=assign(xt,et,c);gc=assign(xc,ec,c);ge=assign(xe,ee,c)
            direct,experts,fallback=fit_experts(xt,y[train],et,gt,len(c))
            pcs=predict_experts(direct,experts,xc,ec,gc);pes=predict_experts(direct,experts,xe,ee,ge)
            pred["bounded"]=blend(pe,pes,ee,.25)
            row["formulas"]["bounded"]=dict(centroids=c.tolist(),direct=audit(direct),experts={str(k):audit(v) for k,v in experts.items()},fallback=fallback,terms=names)
            for k,terms in reduced.items():
                ii=[names.index(n) for n in terms]+[names.index("missing_"+n) for n in terms if n.startswith("W")]
                try:
                    model=fit_binary(xt[...,ii],y[train],et,100)
                    pred[k]=blend(pe,predict_binary(model,xe[...,ii],ee),ee,.25)
                    row["formulas"][k]={**audit(model),"terms":[names[j] for j in ii],"correction_inputs":len(ii),"fitted_parameters":len(ii)+1}
                except ValueError as exc:row["abstained"][k]=str(exc)
            try:
                models=distill(xc,pc,pcs,ec,names,min_names)
                for budget in (3,6,9):
                    k="distill"+str(budget)
                    if budget not in models:row["abstained"][k]="INSUFFICIENT_NONCONSTANT_FEATURES";continue
                    model=models[budget];pred[k]=predict_distill(model,xe,pe,ee)
                    row["formulas"][k]={**model,"correction_inputs":budget,"fitted_parameters":budget+1}
            except ValueError as exc:row["abstained"]["distill"]=str(exc)
        except ValueError as exc:row["abstained"]["bounded"]=str(exc)
        del xt,xc,xe
        daily={}
        for k,s in pred.items():
            if not np.array_equal(np.isfinite(s),ee):raise ValueError("Prediction coverage mismatch")
            rec=dict(metrics=describe(s,ye,de,ee,min_names,prob=True,constant=base["base"]),events={},paired={})
            row["models"][k]=rec
            daily[k]={"brier":daily_brier(s,ye,ee,min_names)}
            for frac in (.01,.05,.10):
                arr,counts=daily_events(s,ye,de,ee,min_names,frac)
                daily[k][frac]=arr
                rec["events"][str(frac)]=dict(counts=counts,days=int(np.isfinite(arr[:,0]).sum()),**{n:float(np.nanmean(arr[:,j])) if np.isfinite(arr[:,j]).any() else None for j,n in enumerate(event_names)})
        for family,variants in families.items():
            if family not in daily:continue
            frac=.01 if family=="high" else .05
            for k in variants:
                if k not in daily:continue
                row["models"][k]["swaps"]=swaps(pred[family],pred[k],ye,de,ee,min_names)
                pair={"precision":noninferiority(daily[k][frac][:,0]-daily[family][frac][:,0],.005),
                      "brier":noninferiority(daily[family]["brier"]-daily[k]["brier"],.0002),
                      "down_only":noninferiority(daily[family][frac][:,3]-daily[k][frac][:,3],.005)}
                for metric,v in pair.items():tests[f"{period}:{family}:{k}:{metric}"]=v["p"]
                row["models"][k]["paired"]=pair
        print(kind+" "+period+" complete",flush=True)
    hp=holm(tests)
    decisions={};freeze={}
    for family,variants in families.items():
        for k in variants:
            flags=[]
            for row in report["folds"]:
                pair=row["models"].get(k,{}).get("paired",{})
                for metric,v in pair.items():v["holm"]=hp[f"{row['period']}:{family}:{k}:{metric}"]
                flags.append(len(pair)==3 and all(v["days"]>=100 and v["delta"] is not None and v["delta"]+v["margin"]>0 and v["holm"]<.05 for v in pair.values()))
            decisions[k]=dict(family=family,folds=flags,development_pass=len(flags)==2 and all(flags))
        passing=[k for k in variants if decisions[k]["development_pass"]]
        freeze[family]=min(passing,key=lambda k:(max(row["formulas"][k]["fitted_parameters"] for row in report["folds"]),k)) if passing else family
    report["decisions"]=decisions;report["proposed_freeze"]=freeze
    (out/"parsimony_summary.json").write_text(json.dumps(clean(report),allow_nan=False,indent=2))
    print("PARSIMONY_DECISIONS "+json.dumps(dict(decisions=decisions,proposed_freeze=freeze)),flush=True)
    for row in report["folds"]:
        short={**row,"formulas":{k:{a:b for a,b in v.items() if a not in ("direct","experts","centroids")} for k,v in row["formulas"].items()},"models":{k:{**v,"metrics":{"top":v["metrics"]["top"],"brier":v["metrics"].get("brier")}} for k,v in row["models"].items()}}
        print("PARSIMONY_SUMMARY "+json.dumps(clean(dict(endpoint=kind,**short,holdout_read=False)),allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--endpoint",choices=["close","touch","trend"],required=True)
    args=a.parse_args();run(args.data,args.out,args.endpoint)
