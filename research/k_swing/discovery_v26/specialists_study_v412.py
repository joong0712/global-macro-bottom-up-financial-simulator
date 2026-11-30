"""V412 error cohort specialists."""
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
    w,wn=add_changes(w,x,wn,list(LEAVES45))
    original=cohort.copy();cohort&=np.isfinite(w).all(-1)
    z=encode(y,down);both=kind=="touch"
    mag=-vol if kind=="trend" else vol+x[...,LEAVES45.index("range")]
    report=dict(endpoint=kind,folds=[],holdout_read=False)
    tests={};effect_tests={}
    comparisons={k:("old","intercepts") if k in ("both_linear","both_symbolic") else ("old",) for k in ("intercepts","high_linear","low_linear","both_linear","both_symbolic")}
    for end,period in [(2020,"2021-2022"),(2022,"2023-2024")]:
        a,b=PERIODS[period];vm=(dates>=a)&(dates<=b)
        train=prior_mask(years,end,h=20);cm=(years==end)&prior_mask(years,end+1,h=20)
        ec=cohort[cm];ee=cohort[vm];wc=w[cm];we=w[vm]
        yc=y[cm];ye=y[vm];dc=down[cm];de=down[vm]
        ref=reference(z[train],signal[train],100);baseconst=float(ref[1]+ref[3])
        row=dict(period=period,coverage=dict(correction_original=int(original[cm].sum()),correction_common=int(ec.sum()),outer_original=int(original[vm].sum()),outer_common=int(ee.sum())),baselines={})
        for family in ("multi","magnitude"):
            prefix=period+":"+family+":"
            for k,comps in comparisons.items():
                for c in comps:
                    for metric in ("brier","precision"):tests[prefix+k+":"+c+":"+metric]=1.
            for g in ("high","low"):
                for n in wn:effect_tests[prefix+g+":"+n]=1.
            try:
                if family=="multi":
                    model=fit_multi(x[train],z[train],signal[train],both)
                    pc=scores(predict_multi(model,x[cm],ec))["U"]
                    pe=scores(predict_multi(model,x[vm],ee))["U"]
                else:
                    xx=mag[...,None];model=fit_binary(xx[train],y[train],signal[train],100)
                    pc=predict_binary(model,xx[cm],ec);pe=predict_binary(model,xx[vm],ee)
            except ValueError as exc:
                row["baselines"][family]=dict(abstained=str(exc));continue
            hc,lc=split(pc,ec,min_names);he,le=split(pe,ee,min_names)
            rec=dict(diagnosis={},formulas={},models={},abstained={})
            row["baselines"][family]=rec
            fits={k:{} for k in ("intercept","linear","symbolic")}
            for g,mask in (("high",hc),("low",lc)):
                q=contrasts(pc,yc,dc,mask,wc,vol[cm],turn[cm])
                obs=mask&np.isfinite(yc)&np.isfinite(dc)
                rec["diagnosis"][g]=dict(signal=int(mask.sum()),observed=int(obs.sum()),up=int((obs&(yc==1)).sum()),down_only=int((obs&(yc==0)&(dc==1)).sum()),both=int((obs&(yc==1)&(dc==1)).sum()),features=dict(zip(wn,q)))
                for n,v in zip(wn,q):effect_tests[prefix+g+":"+n]=v["p"]
                for variant in fits:
                    m,info=fit_expert(pc,yc,wc,mask,wn,q,variant,5 if g=="high" else 20)
                    rec["formulas"][variant+":"+g]=info
                    if m is not None:fits[variant][g]=m
                    else:rec["abstained"][variant+":"+g]=info.get("reason","FIT_FAILED")
            pred={"old":pe}
            for k,variant,groups in (("intercepts","intercept",("high","low")),("high_linear","linear",("high",)),("low_linear","linear",("low",)),("both_linear","linear",("high","low")),("both_symbolic","symbolic",("high","low"))):
                if all(g in fits[variant] for g in groups):
                    pred[k]=combine(pe,we,ee,he,le,{g:fits[variant][g] for g in groups})
                else:rec["abstained"][k]="MISSING_EXPERT"
            daily={}
            for k,s in pred.items():
                if not np.array_equal(np.isfinite(s),ee):raise ValueError("Common sample prediction mismatch")
                d=describe(s,ye,de,ee,min_names,prob=True,constant=baseconst)
                pr,counts=paired_days(s,ye,de,ee,min_names)
                daily[k]=(daily_brier(s,ye,ee,min_names),pr[:,0])
                rec["models"][k]=dict(metrics=d,counts=counts,swaps=swaps(pe,s,ye,de,ee,min_names),top_gap=top_gap(s,ye,ee,min_names),paired={})
            for k,comps in comparisons.items():
                if k not in daily:continue
                for c in comps:
                    if c not in daily:continue
                    pair={}
                    for j,metric in enumerate(("brier","precision")):
                        delta=daily[k][j]-daily[c][j];ok=np.isfinite(delta)
                        q=dict(days=int(ok.sum()),delta=float(delta[ok].mean()) if ok.any() else None,p=p_two(delta))
                        tests[prefix+k+":"+c+":"+metric]=q["p"];pair[metric]=q
                    rec["models"][k]["paired"][c]=pair
        report["folds"].append(row)
        print(kind+" "+period+" complete",flush=True)
    hp=holm(tests);hf=holm(effect_tests)
    for row in report["folds"]:
        for family,rec in row["baselines"].items():
            if "models" not in rec:continue
            prefix=row["period"]+":"+family+":"
            for g,q in rec["diagnosis"].items():
                for n,v in q["features"].items():v["holm"]=hf[prefix+g+":"+n]
            for k,m in rec["models"].items():
                for c,pair in m["paired"].items():
                    for metric,v in pair.items():v["holm"]=hp[prefix+k+":"+c+":"+metric]
    decisions={}
    for family in ("multi","magnitude"):
        for k in ("both_linear","both_symbolic"):
            flags=[]
            for row in report["folds"]:
                pair=row["baselines"].get(family,{}).get("models",{}).get(k,{}).get("paired",{})
                ok=True
                for c in ("old","intercepts"):
                    p=pair.get(c,{}).get("precision",{});b=pair.get(c,{}).get("brier",{})
                    ok=ok and p.get("delta") is not None and p["delta"]>=.005 and p["holm"]<.05 and b.get("delta") is not None and b["delta"]<=.0002
                flags.append(bool(ok))
            decisions[family+":"+k]=dict(folds=flags,development_pass=len(flags)==2 and all(flags))
    report["decisions"]=decisions
    (out/"specialists_summary.json").write_text(json.dumps(clean(report),allow_nan=False,indent=2))
    print("SPECIALISTS_DECISIONS "+json.dumps(decisions),flush=True)
    for row in report["folds"]:
        short={**row,"baselines":{k:{**v,"formulas":{j:{a:b for a,b in q.items() if a!="generations"} for j,q in v.get("formulas",{}).items()},"models":{j:{**m,"metrics":{"top":m["metrics"]["top"],"brier":m["metrics"].get("brier"),"auc":m["metrics"].get("auc"),"average_precision":m["metrics"].get("average_precision")}} for j,m in v.get("models",{}).items()}} for k,v in row["baselines"].items()}}
        print("SPECIALISTS_SUMMARY "+json.dumps(clean(dict(endpoint=kind,**short,holdout_read=False)),allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--endpoint",choices=["close","touch","trend"],required=True)
    args=a.parse_args();run(args.data,args.out,args.endpoint)
