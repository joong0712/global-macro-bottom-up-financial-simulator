"""V413 frozen event subtype specialists."""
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
    ids=[wn.index(k) for k in ("W01","W05","W07")];w=w[...,ids]
    names=list(LEAVES45)+["W01","W05","W07","missing_W01","missing_W05","missing_W07"]
    z=encode(y,down);both=kind=="touch";mag=-vol if kind=="trend" else vol+x[...,LEAVES45.index("range")]
    report=dict(endpoint=kind,folds=[],holdout_read=False);tests={}
    candidates=("direct26","subtype","bounded","high","combined")
    for end,period in [(2020,"2021-2022"),(2022,"2023-2024")]:
        a,b=PERIODS[period];vm=(dates>=a)&(dates<=b)
        train=prior_mask(years,end,h=20);cm=(years==end)&prior_mask(years,end+1,h=20)
        et=signal[train];ec=cohort[cm];ee=cohort[vm]
        yc=y[cm];ye=y[vm];dc=down[cm];de=down[vm]
        ref=reference(z[train],signal[train],100);baseconst=float(ref[1]+ref[3])
        row=dict(period=period,feature_names=names,coverage=dict(outer_original=int(ee.sum()),outer_complete=int((ee&np.isfinite(w[vm]).all(-1)).sum()),outer_used=int(ee.sum()),missing_rates=[float((~np.isfinite(w[vm][ee][:,j])).mean()) for j in range(3)]),baselines={})
        for family in ("multi","magnitude"):
            for k in candidates:
                for metric in ("brier","precision1","precision5"):tests[period+":"+family+":"+k+":"+metric]=1.
        try:
            med=fit_medians(w[train],et)
            xt=pattern_features(x[train],w[train],med);xc=pattern_features(x[cm],w[cm],med);xe=pattern_features(x[vm],w[vm],med)
            c,info=fit_centroids(xt,y[train],et);gt=assign(xt,et,c);gc=assign(xc,ec,c);ge=assign(xe,ee,c)
            direct,experts,fallback=fit_experts(xt,y[train],et,gt,len(c))
            pcsub=predict_experts(direct,experts,xc,ec,gc);pesub=predict_experts(direct,experts,xe,ee,ge)
            pedirect=predict_binary(direct,xe,ee)
            row["subtypes"]={**info,"medians":med.tolist(),"fallback":fallback,"direct":audit(direct),"experts":{str(g):audit(m) for g,m in experts.items()}}
        except ValueError as exc:
            row["abstained"]=str(exc);report["folds"].append(row);continue
        for family in ("multi","magnitude"):
            prefix=period+":"+family+":"
            if family=="multi":
                model=fit_multi(x[train],z[train],et,both)
                pc=scores(predict_multi(model,x[cm],ec))["U"]
                pe=scores(predict_multi(model,x[vm],ee))["U"]
                pt=scores(predict_multi(model,x[train],et))["U"]
            else:
                xx=mag[...,None];model=fit_binary(xx[train],y[train],et,100)
                pc=predict_binary(model,xx[cm],ec);pe=predict_binary(model,xx[vm],ee);pt=predict_binary(model,xx[train],et)
            rec=dict(train_subtypes=subtype_counts(gt,y[train],down[train],et,pt,100,len(c)),outer_subtypes=subtype_counts(ge,ye,de,ee,pe,min_names,len(c)),models={})
            row["baselines"][family]=rec
            weight,grid=select_weight(pc,pcsub,yc,dc,ec,min_names)
            rec["weight"]=weight;rec["inner_grid"]=grid
            bounded=blend(pe,pesub,ee,weight)
            beta,info=fit_high(pc,yc,xc[...,20:],ec,min_names)
            rec["high_formula"]=info
            he,_=split(pe,ee,min_names)
            pred={"old":pe,"direct26":pedirect,"subtype":pesub,"bounded":bounded}
            if beta is not None:
                pred["high"]=apply_high(pe,xe[...,20:],ee,he,beta)
                pred["combined"]=apply_high(bounded,xe[...,20:],ee,he,beta)
            daily={}
            for k,s in pred.items():
                if not np.array_equal(np.isfinite(s),ee):raise ValueError("Prediction coverage mismatch")
                d=describe(s,ye,de,ee,min_names,prob=True,constant=baseconst)
                daily[k]=(daily_brier(s,ye,ee,min_names),daily_precision(s,ye,de,ee,min_names,.01),daily_precision(s,ye,de,ee,min_names,.05))
                valid=ee&np.isfinite(ye)&np.isfinite(s)
                logloss=[]
                for i,m in enumerate(valid):
                    if m.sum()>=min_names:
                        q=np.clip(s[i,m],1e-12,1-1e-12);t=ye[i,m]
                        logloss.append(float(-np.mean(t*np.log(q)+(1-t)*np.log1p(-q))))
                rec["models"][k]=dict(metrics=d,logloss=float(np.mean(logloss)) if logloss else None,swaps=swaps(pe,s,ye,de,ee,min_names),top_gap=top_gap(s,ye,ee,min_names),paired={})
                if k=="old":continue
                for j,metric in enumerate(("brier","precision1","precision5")):
                    delta=daily[k][j]-daily["old"][j];ok=np.isfinite(delta)
                    q=dict(days=int(ok.sum()),delta=float(delta[ok].mean()) if ok.any() else None,p=p_two(delta))
                    tests[prefix+k+":"+metric]=q["p"];rec["models"][k]["paired"][metric]=q
            if "combined" in daily:
                rec["combined_vs_bounded"]={}
                for j,metric in enumerate(("brier","precision1","precision5")):
                    delta=daily["combined"][j]-daily["bounded"][j];ok=np.isfinite(delta)
                    rec["combined_vs_bounded"][metric]=dict(days=int(ok.sum()),delta=float(delta[ok].mean()) if ok.any() else None,p=p_two(delta))
        report["folds"].append(row)
        print(kind+" "+period+" complete",flush=True)
    hp=holm(tests)
    for row in report["folds"]:
        for family,rec in row["baselines"].items():
            for k,m in rec["models"].items():
                for metric,v in m["paired"].items():v["holm"]=hp[row["period"]+":"+family+":"+k+":"+metric]
    decisions={}
    for family in ("multi","magnitude"):
        for k in candidates:
            for metric in ("precision1","precision5"):
                flags=[]
                for row in report["folds"]:
                    q=row["baselines"].get(family,{}).get("models",{}).get(k,{}).get("paired",{})
                    p=q.get(metric,{});b=q.get("brier",{})
                    flags.append(bool(p.get("days",0)>=100 and b.get("days",0)>=100 and p.get("delta") is not None and p["delta"]>=.005 and p["holm"]<.05 and b.get("delta") is not None and b["delta"]<=.0002))
                decisions[family+":"+k+":"+metric]=dict(folds=flags,development_pass=len(flags)==2 and all(flags))
    report["decisions"]=decisions
    (out/"pattern_summary.json").write_text(json.dumps(clean(report),allow_nan=False,indent=2))
    print("PATTERN_DECISIONS "+json.dumps(decisions),flush=True)
    for row in report["folds"]:
        short={**row,"subtypes":{k:v for k,v in row.get("subtypes",{}).items() if k not in ("direct","experts")},"baselines":{k:{**v,"models":{j:{**m,"metrics":{"top":m["metrics"]["top"],"brier":m["metrics"].get("brier"),"auc":m["metrics"].get("auc"),"average_precision":m["metrics"].get("average_precision")}} for j,m in v.get("models",{}).items()}} for k,v in row["baselines"].items()}}
        print("PATTERN_SUMMARY "+json.dumps(clean(dict(endpoint=kind,**short,holdout_read=False)),allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--endpoint",choices=["close","touch","trend"],required=True)
    args=a.parse_args();run(args.data,args.out,args.endpoint)
