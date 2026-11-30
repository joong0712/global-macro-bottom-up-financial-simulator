"""V423 Fibonacci incremental comparisons."""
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
from .fibonacci_v423 import fib_grid,FIB_VALUES,select_ratio,cross_pairs
from itertools import chain
from .grid_v422 import grid,GRID_VALUES,compact,stats,choose as choose_grid,join,design,correct,tune
from .technical_v420 import technical_features,funnel,corrected,ranking,fit_groups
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
    names=[];meta=[];rows=[]
    volume=p.volume.where(p.traded).mul(scale)
    for group,sub,coord,name,feature in chain(grid(cl,p.high.where(p.traded).div(scale),p.low.where(p.traded).div(scale),volume),fib_grid(cl,p.high.where(p.traded).div(scale),p.low.where(p.traded).div(scale))):
        meta.append(dict(family=group,sub=sub,coord=coord,name=name));names.append(name)
        rows.append(feature.loc[dates].to_numpy(dtype=np.int8))
    tx=np.stack(rows,axis=-1);del rows,feature,volume
    nf=len(names)
    regime=np.where(market20>.03,1,np.where(market20<-.03,-1,0));market_known=np.isfinite(market20)
    del wr,raw_features,raw,extra,graw,draw,lraw,old,path,ret,m,q,scale,cl,op,p,elig,turnover
    out.mkdir(parents=True,exist_ok=True)
    y,down=labels(pp,kind,.05 if kind=="trend" else .10)
    cohort=signal&prior_trend if kind=="trend" else signal
    min_names=20 if kind=="trend" else 100
    w=w[...,[wn.index(k) for k in ("W01","W05","W07")]]
    mag=-vol if kind=="trend" else vol+x[...,LEAVES45.index("range")]
    variants=("conventional","fib_only","placebo_only","mixed","mixed_placebo","mixed_interaction")
    nf0=sum(m["family"] not in ("fib","placebo") for m in meta)
    fi=[j for j,m in enumerate(meta) if m["family"]=="fib"]
    pi=[j for j,m in enumerate(meta) if m["family"]=="placebo"]
    if (nf0,len(fi),len(pi))!=(103,48,48):raise ValueError("Grid count")
    report=dict(endpoint=kind,holdout_read=False,folds=[],technical_names=names,grid_meta=meta,grid_values={**GRID_VALUES,**FIB_VALUES})
    tests={}
    event_names=("up","down","up_only","down_only","both","neither","exclusive_up_share")
    for end,period in [(2020,"2021-2022"),(2022,"2023-2024")]:
        a,b=PERIODS[period];vm=(dates>=a)&(dates<=b)
        train=prior_mask(years,end,h=20);cm=(years==end)&prior_mask(years,end+1,h=20)
        et=signal[train];ec=cohort[cm];ee=cohort[vm]
        yc=y[cm];ye=y[vm];dc=down[cm];de=down[vm]
        row=dict(period=period,models={},formulas={},abstained={},outer_signal=int(ee.sum()),discovery_dates=110,embargo_dates=20,confirmation_dates=max(0,int(cm.sum())-130))
        report["folds"].append(row)
        for family in ("high","bounded"):
            for k in variants:
                for metric in ("precision","brier","down_only"):tests[f"{period}:{family}:{k}:{metric}"]=1.
        xx=mag[...,None];base=fit_binary(xx[train],y[train],et,100)
        pc=predict_binary(base,xx[cm],ec);pe=predict_binary(base,xx[vm],ee)
        med=fit_medians(w[train],et)
        xt=pattern_features(x[train],w[train],med);xc=pattern_features(x[cm],w[cm],med);xe=pattern_features(x[vm],w[vm],med)
        beta,info=fit_high(pc,yc,xc[...,20:],ec,min_names);row["formulas"]["high_base"]=info
        bases={}
        if beta is not None:
            hi,_=split(pe,ee,min_names);bases["high"]=(pc,apply_high(pe,xe[...,20:],ee,hi,beta))
        else:row["abstained"]["high"]="INSUFFICIENT_FIT"
        try:
            c,info=fit_centroids(xt,y[train],et)
            gt=assign(xt,et,c);gc=assign(xc,ec,c);ge=assign(xe,ee,c)
            direct,experts,fallback=fit_experts(xt,y[train],et,gt,len(c))
            pcs=predict_experts(direct,experts,xc,ec,gc);pes=predict_experts(direct,experts,xe,ee,ge)
            bases["bounded"]=(blend(pc,pcs,ec,.25),blend(pe,pes,ee,.25))
        except ValueError as exc:row["abstained"]["bounded"]=str(exc)
        del xt,xc,xe
        ac=tx[cm];ae=tx[vm]
        n=len(yc);dis=np.arange(n)<110;val=np.arange(n)>=130
        for family,(p0,p) in bases.items():
            frac=.01 if family=="high" else .05
            tc=funnel(p0,ec);te=funnel(p,ee)
            cc=compact(p0,yc,dc,tc);ce=compact(p,ye,de,te)
            ca=ac[cc["day"],cc["col"]];ea=ae[ce["day"],ce["col"]]
            conv=[];cp=[];fib=[];placebo=[];cross=[];ct={};cpt={};ft={};pt={};it={}
            if val.sum()>=60:
                conv,cp,ct,cpt,short=choose_grid(ca[:,:nf0],cc,meta[:nf0],dis,val)
                fib,ft,_=select_ratio(ca,cc,meta,dis,val,fi)
                placebo,pt,_=select_ratio(ca,cc,meta,dis,val,pi)
                cross,it=cross_pairs(ca,cc,meta,dis,val,fib,[z[0] for z in conv])
            def term_name(ids):return "+".join(names[j] for j in ids)
            rec=dict(selected={k:[term_name(t) for t in ts] for k,ts in dict(conventional=conv+cp,fib=fib,placebo=placebo,interactions=cross).items()},grid=ct,conjunction_grid=cpt,fib_grid=ft,placebo_grid=pt,interaction_grid=it,formulas={},variants={},funnel_rows=int(te.sum()),outer_conditions={})
            row["models"][family]=rec
            # Fixed cells are descriptive, never used to choose the outer model.
            for j in fi+pi:
                rec["outer_conditions"][names[j]]=stats(ea[:,j],ce)
            for t in cross:rec["outer_conditions"][term_name(t)]=stats(join(ea,t),ce)
            rec["ratio_pairs"]={}
            for j in fi:
                control=names[j].replace("fib_","placebo_",1)
                a=rec["outer_conditions"][names[j]];b=rec["outer_conditions"][control]
                rec["ratio_pairs"][names[j]]=dict(control=control,delta_difference=a["delta"][0]-b["delta"][0] if a["delta"][0] is not None and b["delta"][0] is not None else None,days=[a["days"],b["days"]])
            specs={}
            conventional=conv+cp
            if conventional:specs["conventional"]=conventional
            if fib:specs.update(fib_only=fib,mixed=conventional+fib)
            if placebo:specs.update(placebo_only=placebo,mixed_placebo=conventional+placebo)
            if cross:specs["mixed_interaction"]=conventional+fib+cross
            pred={"old":(p,p)}
            for k in variants:
                if k not in specs:
                    rec["formulas"][k]=dict(reason="INSUFFICIENT_CONFIRMED_CONDITIONS");continue
                terms=specs[k]
                z=design(ac,terms)
                beta,info=fit_offset(p0,yc,tc,z,5)
                rec["formulas"][k]={**info,"terms":[term_name(t) for t in terms],"amplitude":.5}
                if beta is None:continue
                q=correct(p,design(ae,terms),ee,te,beta,.5)
                pred[k]=(ranking(q,ee,te),q)
                del z
            rec["incremental_reference"]="conventional" if "conventional" in pred else "old"
            daily={}
            for k,(s,q) in pred.items():
                if not np.array_equal(np.isfinite(s),ee) or not np.array_equal(np.isfinite(q),ee):raise ValueError("Prediction coverage mismatch")
                summary=describe(s,ye,de,ee,min_names,prob=False)
                br=daily_brier(q,ye,ee,min_names)
                v=dict(metrics=summary,brier=float(np.nanmean(br)),events={},paired={})
                rec["variants"][k]=v
                daily[k]={"brier":br}
                for f2 in (.01,.05,.10):
                    arr,counts=daily_events(s,ye,de,ee,min_names,f2)
                    daily[k][f2]=arr
                    v["events"][str(f2)]=dict(counts=counts,days=int(np.isfinite(arr[:,0]).sum()),**{n:float(np.nanmean(arr[:,j])) if np.isfinite(arr[:,j]).any() else None for j,n in enumerate(event_names)})
                if k in variants:v["swaps"]=swaps(p,s,ye,de,ee,min_names)
            for k in variants:
                if k not in daily:continue
                pair={};ref=rec["incremental_reference"] if k.startswith("mixed") else "old"
                for metric,delta in (("precision",daily[k][frac][:,0]-daily[ref][frac][:,0]),("down_only",daily[k][frac][:,3]-daily[ref][frac][:,3]),("brier",daily[k]["brier"]-daily[ref]["brier"])):
                    ok=np.isfinite(delta)
                    v=dict(days=int(ok.sum()),delta=float(delta[ok].mean()) if ok.any() else None,p=p_two(delta))
                    tests[f"{period}:{family}:{k}:{metric}"]=v["p"];pair[metric]=v
                rec["variants"][k]["paired"]=pair;rec["variants"][k]["reference"]=ref
        del ac,ae
        print(kind+" "+period+" complete",flush=True)
    hp=holm(tests);decisions={}
    for family in ("high","bounded"):
        for k in variants:
            flags=[]
            for row in report["folds"]:
                pair=row["models"].get(family,{}).get("variants",{}).get(k,{}).get("paired",{})
                for metric,v in pair.items():v["holm"]=hp[f"{row['period']}:{family}:{k}:{metric}"]
                ok=len(pair)==3 and all(v["days"]>=100 and v["delta"] is not None for v in pair.values())
                flags.append(bool(ok and pair["precision"]["delta"]>=.005 and pair["precision"]["holm"]<.05 and pair["down_only"]["delta"]<=.005 and pair["brier"]["delta"]<=.0002))
            decisions[family+":"+k]=dict(folds=flags,development_pass=len(flags)==2 and all(flags))
    report["decisions"]=decisions
    (out/"fibonacci_summary.json").write_text(json.dumps(clean(report),allow_nan=False,indent=2))
    print("FIB_DECISIONS "+json.dumps(decisions),flush=True)
    for row in report["folds"]:
        short={**row,"models":{k:{**{a:b for a,b in v.items() if a not in ("grid","conjunction_grid","fib_grid","placebo_grid","interaction_grid","outer_conditions","ratio_pairs")},"selected_conditions":{n:a for n,a in v["outer_conditions"].items() if n in sum(v["selected"].values(),[])},"best_fixed_fib":sorted([(n,a) for n,a in v["outer_conditions"].items() if n.startswith("fib_") and "+" not in n and a["days"]>=100 and a["delta"][0] is not None],key=lambda z:-z[1]["delta"][0])[:5],"ratio_comparison":{n:a for n,a in v["ratio_pairs"].items() if n in v["selected"]["fib"]},"variants":{j:{a:b for a,b in m.items() if a!="metrics"} for j,m in v["variants"].items()}} for k,v in row["models"].items()}}
        print("FIB_SUMMARY "+json.dumps(clean(dict(endpoint=kind,**short,holdout_read=False)),allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--endpoint",choices=["close","touch","trend"],required=True)
    args=a.parse_args();run(args.data,args.out,args.endpoint)
