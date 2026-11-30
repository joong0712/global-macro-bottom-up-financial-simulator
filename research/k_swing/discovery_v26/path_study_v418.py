"""V418 path asymmetry research."""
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
    names=[];rows=[]
    for name,feature in path_features(ret,op,cl,p.high.where(p.traded).div(scale),p.low.where(p.traded).div(scale),q):
        names.append(name);rows.append((feature.where(elig).rank(axis=1,pct=True)-.5).loc[dates].to_numpy(dtype=np.float32))
    px=np.stack(rows,axis=-1);del rows,feature
    del wr,raw_features,raw,extra,graw,draw,lraw,old,path,ret,m,q,scale,cl,op,p,elig,turnover
    out.mkdir(parents=True,exist_ok=True)
    y,down=labels(pp,kind,.05 if kind=="trend" else .10)
    cohort=signal&prior_trend if kind=="trend" else signal
    min_names=20 if kind=="trend" else 100
    w=w[...,[wn.index(k) for k in ("W01","W05","W07")]]
    mag=-vol if kind=="trend" else vol+x[...,LEAVES45.index("range")]
    report=dict(endpoint=kind,holdout_read=False,folds=[],ranking_not_probability=True)
    variants=("contrast125","contrast250","selected125","selected250","all125","dual250")
    metrics=("up","up_only","down_only");tests={};effects={}
    event_names=("up","down","up_only","down_only","both","neither","exclusive_up_share")
    for end,period in [(2020,"2021-2022"),(2022,"2023-2024")]:
        a,b=PERIODS[period];vm=(dates>=a)&(dates<=b)
        train=prior_mask(years,end,h=20);cm=(years==end)&prior_mask(years,end+1,h=20)
        et=signal[train];ec=cohort[cm];ee=cohort[vm]
        yc=y[cm];ye=y[vm];dc=down[cm];de=down[vm]
        row=dict(period=period,models={},formulas={},abstained={},outer_signal=int(ee.sum()),availability=dict(train=availability(px[train],et).tolist(),correction=availability(px[cm],ec).tolist(),outer=availability(px[vm],ee).tolist()))
        report["folds"].append(row)
        for family in ("bounded","high"):
            for k in variants:
                for frac in (.01,.05):
                    for metric in metrics:tests[f"{period}:{family}:{k}:{frac}:{metric}"]=1.
        for k in names:effects[period+":"+k]=1.
        xx=mag[...,None];base=fit_binary(xx[train],y[train],et,100)
        pc=predict_binary(base,xx[cm],ec);pe=predict_binary(base,xx[vm],ee)
        try:
            med=fit_medians(w[train],et)
            xt=pattern_features(x[train],w[train],med);xc=pattern_features(x[cm],w[cm],med);xe=pattern_features(x[vm],w[vm],med)
            beta,info=fit_high(pc,yc,xc[...,20:],ec,min_names);row["formulas"]["high_base"]=info
            c,info=fit_centroids(xt,y[train],et)
            gt=assign(xt,et,c);gc=assign(xc,ec,c);ge=assign(xe,ee,c)
            direct,experts,fallback=fit_experts(xt,y[train],et,gt,len(c))
            pcs=predict_experts(direct,experts,xc,ec,gc);pes=predict_experts(direct,experts,xe,ee,ge)
            bc=blend(pc,pcs,ec,.25);be=blend(pe,pes,ee,.25);bases={"bounded":be}
            if beta is not None:
                hi,_=split(pe,ee,min_names);bases["high"]=apply_high(pe,xe[...,20:],ee,hi,beta)
            else:row["abstained"]["high_base"]="INSUFFICIENT_FIT"
            del xt,xc,xe
            med=fit_medians(px[train],et);row["medians"]=med.tolist()
            def optional(a):
                missing=~np.isfinite(a)
                return np.concatenate([np.where(missing,med,a),missing.astype(np.float32)],axis=-1)
            ac=optional(px[cm]);ae=optional(px[vm]);nf=len(names)
            ids,signs,diag=path_diagnose(ac[...,:nf],bc,yc,dc,ec,vol[cm],turn[cm],names)
            row["diagnosis"]=diag
            for k,v in diag["features"].items():effects[period+":"+k]=v["p"]
            _,_,outerdiag=path_diagnose(ae[...,:nf],be,ye,de,ee,vol[vm],turn[vm],names)
            row["outer_descriptive"]={k:{a:b for a,b in v.items() if a!="p"} for k,v in outerdiag["features"].items()}
            dirs={}
            mn=10 if kind=="trend" else 20
            if ids:
                s=2*np.mean(ae[...,ids]*signs,axis=-1)
                dirs.update(contrast125=(s,.125),contrast250=(s,.25))
                row["formulas"]["contrast"]=dict(terms=[names[j] for j in ids],signs=signs.tolist())
                try:
                    ii=ids+[nf+j for j in ids]
                    model,info=fit_exclusive(ac[...,ii],yc,dc,ec,mn)
                    s=2*predict_binary(model,ae[...,ii],ee)-1
                    row["formulas"]["selected"]={**info,"terms":[names[j] for j in ids]+["missing_"+names[j] for j in ids]}
                    dirs.update(selected125=(s,.125),selected250=(s,.25))
                except ValueError as exc:row["abstained"]["selected"]=str(exc)
            else:row["abstained"]["selected"]="NO_STABLE_TERMS"
            for k in ("all125","dual250"):
                try:
                    if k=="all125":
                        model,info=fit_exclusive(ac,yc,dc,ec,mn)
                        s=2*predict_binary(model,ae,ee)-1;amp=.125
                    else:
                        model,info=fit_dual(ac,yc,dc,ec,mn)
                        s=predict_dual(model,ae,ee);amp=.25
                    dirs[k]=(s,amp);row["formulas"][k]={**info,"terms":names+["missing_"+n for n in names]}
                except ValueError as exc:row["abstained"][k]=str(exc)
            del ac,ae
            for family,p in bases.items():
                rec=dict(baseline_brier=float(np.nanmean(daily_brier(p,ye,ee,min_names))),variants={})
                row["models"][family]=rec
                pred={"old":p,**{k:rank_score(p,s,ee,amp) for k,(s,amp) in dirs.items()}}
                daily={}
                for k,s in pred.items():
                    if not np.array_equal(np.isfinite(s),ee):raise ValueError("Ranking coverage mismatch")
                    summary=describe(s,ye,de,ee,min_names,prob=False)
                    rec["variants"][k]=dict(metrics=summary,events={},swaps=swaps(p,s,ye,de,ee,min_names),paired={})
                    daily[k]={}
                    for frac in (.01,.05,.10):
                        arr,counts=daily_events(s,ye,de,ee,min_names,frac)
                        daily[k][frac]=arr
                        rec["variants"][k]["events"][str(frac)]=dict(counts=counts,days=int(np.isfinite(arr[:,0]).sum()),**{n:float(np.nanmean(arr[:,j])) if np.isfinite(arr[:,j]).any() else None for j,n in enumerate(event_names)})
                for k in variants:
                    left,right=k,"old"
                    if left not in daily or right not in daily:continue
                    dest=rec["variants"][left]["paired"]
                    dest[right]={}
                    for frac in (.01,.05):
                        pair={}
                        for j,metric in ((0,"up"),(2,"up_only"),(3,"down_only")):
                            delta=daily[left][frac][:,j]-daily[right][frac][:,j];ok=np.isfinite(delta)
                            q=dict(days=int(ok.sum()),delta=float(delta[ok].mean()) if ok.any() else None,p=p_two(delta))
                            tests[f"{period}:{family}:{k}:{frac}:{metric}"]=q["p"];pair[metric]=q
                        dest[right][str(frac)]=pair
        except ValueError as exc:row["abstained"]["research"]=str(exc)
        print(kind+" "+period+" complete",flush=True)
    hp=holm(tests);hf=holm(effects)
    for row in report["folds"]:
        for k,v in row.get("diagnosis",{}).get("features",{}).items():v["holm"]=hf[row["period"]+":"+k]
        for family,rec in row["models"].items():
            for k,m in rec["variants"].items():
                for comp,pairs in m["paired"].items():
                    for frac,pair in pairs.items():
                        for metric,v in pair.items():v["holm"]=hp[f"{row['period']}:{family}:{k}:{frac}:{metric}"]
    decisions={}
    for family in ("bounded","high"):
        for k in variants:
            for frac in (.01,.05):
                flags=[];ups=[]
                for row in report["folds"]:
                    pair=row["models"].get(family,{}).get("variants",{}).get(k,{}).get("paired",{}).get("old",{}).get(str(frac),{})
                    up=pair.get("up",{});u=pair.get("up_only",{});d=pair.get("down_only",{})
                    ok=all(a.get("days",0)>=100 and a.get("delta") is not None for a in (up,u,d))
                    flags.append(bool(ok and up["delta"]>=-.005 and u["delta"]>=.005 and d["delta"]<=-.005 and u["holm"]<.05 and d["holm"]<.05))
                    ups.append(bool(ok and up["delta"]>=.005 and up["holm"]<.05 and d["delta"]<=.005))
                decisions[f"{family}:{k}:{frac}"]=dict(direction_folds=flags,direction_pass=len(flags)==2 and all(flags),up_folds=ups,up_pass=len(ups)==2 and all(ups))
    report["decisions"]=decisions
    (out/"path_summary.json").write_text(json.dumps(clean(report),allow_nan=False,indent=2))
    print("PATH_DECISIONS "+json.dumps(decisions),flush=True)
    for row in report["folds"]:
        short={**row,"diagnosis":{k:v for k,v in row.get("diagnosis",{}).items() if k!="absolute_corr"},"models":{k:{**v,"variants":{j:{a:b for a,b in m.items() if a!="metrics"} for j,m in v["variants"].items()}} for k,v in row["models"].items()}}
        print("PATH_SUMMARY "+json.dumps(clean(dict(endpoint=kind,**short,holdout_read=False)),allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--endpoint",choices=["close","touch","trend"],required=True)
    args=a.parse_args();run(args.data,args.out,args.endpoint)
