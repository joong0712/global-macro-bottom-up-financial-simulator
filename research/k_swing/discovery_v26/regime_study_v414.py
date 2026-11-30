"""V414 market-state adaptation."""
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
from .regime_v414 import fit_context,context,context_features,select_regime_weights,apply_regime,fit_market_offset,apply_market_offset,regime_report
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
    breadth=ret.gt(0).where(elig&ret.notna()).mean(axis=1).rolling(20,min_periods=20).mean().loc[dates].to_numpy()
    market_raw=np.column_stack([market20,marketvol,breadth])
    del wr,raw_features,raw,extra,graw,draw,lraw,old,path,ret,m,q,scale,cl,op,p,elig,turnover
    out.mkdir(parents=True,exist_ok=True)
    y,down=labels(pp,kind,.05 if kind=="trend" else .10)
    cohort=signal&prior_trend if kind=="trend" else signal
    min_names=20 if kind=="trend" else 100
    w=w[...,[wn.index(k) for k in ("W01","W05","W07")]]
    z=encode(y,down);both=kind=="touch";mag=-vol if kind=="trend" else vol+x[...,LEAVES45.index("range")]
    report=dict(endpoint=kind,folds=[],holdout_read=False);tests={}
    comparisons={k:("old","global") if k=="regime" else ("old","constant") if k=="market" else ("old",) for k in ("direct26","context38","global","regime","constant","market")}
    for end,period in [(2020,"2021-2022"),(2022,"2023-2024")]:
        a,b=PERIODS[period];vm=(dates>=a)&(dates<=b)
        train=prior_mask(years,end,h=20);cm=(years==end)&prior_mask(years,end+1,h=20)
        et=signal[train];ec=cohort[cm];ee=cohort[vm]
        yc=y[cm];ye=y[vm];dc=down[cm];de=down[vm]
        ref=reference(z[train],et,100);baseconst=float(ref[1]+ref[3])
        row=dict(period=period,baselines={})
        for family in ("multi","magnitude"):
            for k,comps in comparisons.items():
                for comp in comps:
                    for metric in ("brier","precision1","precision5"):tests[period+":"+family+":"+k+":"+comp+":"+metric]=1.
        try:
            mu,sd,cut=fit_context(market_raw,train);ctx,g=context(market_raw,mu,sd,cut)
            med=fit_medians(w[train],et)
            xt=pattern_features(x[train],w[train],med);xc=pattern_features(x[cm],w[cm],med);xe=pattern_features(x[vm],w[vm],med)
            c,info=fit_centroids(xt,y[train],et)
            gt=assign(xt,et,c);gc=assign(xc,ec,c);ge=assign(xe,ee,c)
            direct,experts,fallback=fit_experts(xt,y[train],et,gt,len(c))
            pcsub=predict_experts(direct,experts,xc,ec,gc);pesub=predict_experts(direct,experts,xe,ee,ge)
            pedirect=predict_binary(direct,xe,ee)
            ctxt=context_features(xt,ctx[train],LEAVES45.index("vol20"),21)
            modelctx=fit_binary(ctxt,y[train],et,100);del ctxt
            ctxe=context_features(xe,ctx[vm],LEAVES45.index("vol20"),21)
            pectx=predict_binary(modelctx,ctxe,ee);del ctxe
            row["context"]=dict(median=mu.tolist(),scale=sd.tolist(),vol_cut=cut,missing_dates=(~np.isfinite(market_raw[vm])).sum(0).tolist(),model=audit(modelctx),subtype_fallback=fallback)
        except ValueError as exc:
            row["abstained"]=str(exc);report["folds"].append(row);continue
        for family in ("multi","magnitude"):
            prefix=period+":"+family+":"
            if family=="multi":
                model=fit_multi(x[train],z[train],et,both)
                pc=scores(predict_multi(model,x[cm],ec))["U"];pe=scores(predict_multi(model,x[vm],ee))["U"]
            else:
                xx=mag[...,None];model=fit_binary(xx[train],y[train],et,100)
                pc=predict_binary(model,xx[cm],ec);pe=predict_binary(model,xx[vm],ee)
            glob,weights,info=select_regime_weights(pc,pcsub,yc,dc,ec,g[cm],min_names)
            rec=dict(global_weight=glob,regime_weights=weights,inner_selection=info,inner_regimes=regime_report(pc,yc,dc,ec,g[cm],min_names),models={},offsets={},abstained={})
            row["baselines"][family]=rec
            pred={"old":pe,"direct26":pedirect,"context38":pectx,"global":blend(pe,pesub,ee,glob),"regime":apply_regime(pe,pesub,ee,g[vm],glob,weights)}
            for k in ("constant","market"):
                beta,info=fit_market_offset(pc,yc,ec,ctx[cm],min_names,constant=k=="constant")
                rec["offsets"][k]=info
                if beta is not None:pred[k]=apply_market_offset(pe,ee,ctx[vm],beta)
                else:rec["abstained"][k]=info
            daily={}
            for k,s in pred.items():
                if not np.array_equal(np.isfinite(s),ee):raise ValueError("Prediction coverage mismatch")
                d=describe(s,ye,de,ee,min_names,prob=True,constant=baseconst)
                daily[k]=(daily_brier(s,ye,ee,min_names),daily_precision(s,ye,de,ee,min_names,.01),daily_precision(s,ye,de,ee,min_names,.05))
                ll=[]
                for i,m in enumerate(ee&np.isfinite(ye)&np.isfinite(s)):
                    if m.sum()>=min_names:
                        q=np.clip(s[i,m],1e-12,1-1e-12);t=ye[i,m]
                        ll.append(float(-np.mean(t*np.log(q)+(1-t)*np.log1p(-q))))
                rec["models"][k]=dict(metrics=d,logloss=float(np.mean(ll)) if ll else None,swaps=swaps(pe,s,ye,de,ee,min_names),top_gap=top_gap(s,ye,ee,min_names),regimes=regime_report(s,ye,de,ee,g[vm],min_names),paired={})
            for k,comps in comparisons.items():
                if k not in daily:continue
                for comp in comps:
                    if comp not in daily:continue
                    pair={}
                    for j,metric in enumerate(("brier","precision1","precision5")):
                        delta=daily[k][j]-daily[comp][j];ok=np.isfinite(delta)
                        q=dict(days=int(ok.sum()),delta=float(delta[ok].mean()) if ok.any() else None,p=p_two(delta))
                        tests[prefix+k+":"+comp+":"+metric]=q["p"];pair[metric]=q
                    rec["models"][k]["paired"][comp]=pair
        report["folds"].append(row)
        print(kind+" "+period+" complete",flush=True)
    hp=holm(tests)
    for row in report["folds"]:
        for family,rec in row["baselines"].items():
            for k,m in rec["models"].items():
                for comp,pair in m["paired"].items():
                    for metric,v in pair.items():v["holm"]=hp[row["period"]+":"+family+":"+k+":"+comp+":"+metric]
    decisions={}
    for family in ("multi","magnitude"):
        for k,comps in (("regime",("old","global")),("market",("old","constant"))):
            flags=[]
            for row in report["folds"]:
                model=row["baselines"].get(family,{}).get("models",{}).get(k,{})
                ok=bool(model)
                for comp in comps:
                    pair=model.get("paired",{}).get(comp,{})
                    p=pair.get("precision5",{});b=pair.get("brier",{})
                    ok=ok and p.get("days",0)>=100 and b.get("days",0)>=100 and p.get("delta") is not None and b.get("delta") is not None
                    if ok:
                        if k=="regime":ok=p["delta"]>=.005 and p["holm"]<.05 and b["delta"]<=.0002
                        else:ok=b["delta"]<0 and b["holm"]<.05 and model["swaps"]["added"]==0
                flags.append(bool(ok))
            decisions[family+":"+k]=dict(folds=flags,development_pass=len(flags)==2 and all(flags))
    report["decisions"]=decisions
    (out/"regime_summary.json").write_text(json.dumps(clean(report),allow_nan=False,indent=2))
    print("REGIME_DECISIONS "+json.dumps(decisions),flush=True)
    for row in report["folds"]:
        short={**row,"context":{k:v for k,v in row.get("context",{}).items() if k!="model"},"baselines":{k:{**v,"models":{j:{**m,"metrics":{"top":m["metrics"]["top"],"brier":m["metrics"].get("brier")}} for j,m in v.get("models",{}).items()}} for k,v in row["baselines"].items()}}
        print("REGIME_SUMMARY "+json.dumps(clean(dict(endpoint=kind,**short,holdout_read=False)),allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--endpoint",choices=["close","touch","trend"],required=True)
    args=a.parse_args();run(args.data,args.out,args.endpoint)
