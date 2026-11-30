"""V411 residual weakness diagnosis and frozen correction."""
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
    original=cohort.copy();cohort&=np.isfinite(w).all(-1)
    z=encode(y,down);both=kind=="touch"
    mag=-vol if kind=="trend" else vol+x[...,LEAVES45.index("range")]
    report=dict(endpoint=kind,folds=[],holdout_read=False)
    tests={};effect_tests={}
    def summary(p,yy,dd,mask,ww,xx,vv,tt,mm,mv,cut):
        effects,groups,corr,daily,counts=diagnose(p,yy,dd,mask,ww,xx,vv,tt,min_names)
        terms,cor=choose(effects,corr,wn,len(LEAVES45))
        features={}
        for j,k in enumerate(wn):
            z=effects[:,j];good=np.isfinite(z)
            features[k]=dict(effect=float(z[good].mean()) if good.any() else None,days=int(good.sum()),p=p_two(z),
               group_diffs={name:float(np.nanmean(groups[:,i,j])) if np.isfinite(groups[:,i,j]).any() else None for i,name in enumerate(("tp_fp","fn_tn","fp_down_neutral"))},
               max_old_corr=float(np.nanmax(np.abs(cor[j,:len(LEAVES45)]))) if np.isfinite(cor[j,:len(LEAVES45)]).any() else None)
        regime={}
        for a,sign in (("positive",mm>0),("nonpositive",mm<=0)):
            for b,level in (("high",mv>cut),("low",mv<=cut)):
                mask2=sign&level;d=daily[mask2]
                regime[a+"_"+b]=dict(dates=int(mask2.sum()),selected_observed=int(np.nansum(d[:,3])),**{k:float(np.nanmean(d[:,i])) if np.isfinite(d[:,i]).any() else None for i,k in enumerate(("precision","recall","gap"))})
        return dict(counts=counts,features=features,regimes=regime,terms=[dict(name=k,effect=v,days=n,max_old_corr=r) for _,k,v,n,r in terms]),terms
    for end,period in [(2020,"2021-2022"),(2022,"2023-2024")]:
        a,b=PERIODS[period];vm=(dates>=a)&(dates<=b)
        train=prior_mask(years,end,h=20);cm=(years==end)&prior_mask(years,end+1,h=20)
        ec=cohort[cm];ee=cohort[vm];cut=float(np.nanmedian(marketvol[train]))
        row=dict(period=period,coverage={"correction_original":int(original[cm].sum()),"correction_common":int(ec.sum()),"outer_original":int(original[vm].sum()),"outer_common":int(ee.sum())},market_vol_cut=cut,baselines={})
        for family in ("multi","magnitude"):
            for variant in ("intercept","repair"):
                for metric in ("brier","precision"):tests[period+":"+family+":"+variant+":old:"+metric]=1.
            for metric in ("brier","precision"):tests[period+":"+family+":repair:intercept:"+metric]=1.
            for k in wn:effect_tests[period+":"+family+":"+k]=1.
            try:
                if family=="multi":
                    model=fit_multi(x[train],z[train],signal[train],both)
                    pc=scores(predict_multi(model,x[cm],ec))["U"]
                    pe=scores(predict_multi(model,x[vm],ee))["U"]
                else:
                    xx=mag[...,None]
                    model=fit_binary(xx[train],y[train],signal[train],100)
                    pc=predict_binary(model,xx[cm],ec);pe=predict_binary(model,xx[vm],ee)
            except ValueError as exc:
                row["baselines"][family]=dict(abstained=str(exc));continue
            diag,terms=summary(pc,y[cm],down[cm],ec,w[cm],x[cm],vol[cm],turn[cm],market20[cm],marketvol[cm],cut)
            for k,v in diag["features"].items():effect_tests[period+":"+family+":"+k]=v["p"]
            outer,_=summary(pe,y[vm],down[vm],ee,w[vm],x[vm],vol[vm],turn[vm],market20[vm],marketvol[vm],cut)
            outer.pop("terms",None)
            rec=dict(diagnosis=diag,outer_diagnosis=outer,models={},formulas={},abstained={})
            row["baselines"][family]=rec
            pred={"old":pe};ref=reference(z[train],signal[train],100)
            baseconst=float(ref[1]+ref[3])
            for variant in ("intercept","repair"):
                ids=[] if variant=="intercept" else [j for j,*_ in terms]
                if variant=="repair" and not ids:
                    rec["abstained"][variant]="NO_COMPLEMENTARY_FEATURE";continue
                beta,info=fit_offset(pc,y[cm],ec,w[cm][...,ids],min_names)
                if beta is None:rec["abstained"][variant]=info;continue
                rec["formulas"][variant]={**info,"terms":[wn[j] for j in ids]}
                pred[variant]=apply_offset(pe,w[vm][...,ids],ee,beta)
            daily={}
            for k,s in pred.items():
                if not np.array_equal(np.isfinite(s),ee):raise ValueError("Common sample prediction mismatch")
                d=describe(s,y[vm],down[vm],ee,min_names,prob=True,constant=baseconst)
                b=daily_brier(s,y[vm],ee,min_names)
                pr,counts=paired_days(s,y[vm],down[vm],ee,min_names)
                daily[k]=(b,pr[:,0])
                rec["models"][k]=dict(metrics=d,top_gap=top_gap(s,y[vm],ee,min_names),counts=counts,flags=failure(d),paired={})
            for k in ("intercept","repair"):
                if k not in daily:continue
                for comparator in ("old","intercept") if k=="repair" else ("old",):
                    if comparator not in daily:continue
                    pair={}
                    for j,metric in enumerate(("brier","precision")):
                        delta=daily[k][j]-daily[comparator][j];ok=np.isfinite(delta)
                        q=dict(days=int(ok.sum()),delta=float(delta[ok].mean()) if ok.any() else None,p=p_two(delta))
                        tests[period+":"+family+":"+k+":"+comparator+":"+metric]=q["p"];pair[metric]=q
                    rec["models"][k]["paired"][comparator]=pair
        report["folds"].append(row)
        print(kind+" "+period+" complete",flush=True)
    hp=holm(tests);he=holm(effect_tests)
    for row in report["folds"]:
        period=row["period"]
        for family,rec in row["baselines"].items():
            if "models" not in rec:continue
            for k,v in rec["diagnosis"]["features"].items():v["holm"]=he[period+":"+family+":"+k]
            for k,m in rec["models"].items():
                for comparator,pair in m["paired"].items():
                    for metric,v in pair.items():v["holm"]=hp[period+":"+family+":"+k+":"+comparator+":"+metric]
    decisions={}
    for family in ("multi","magnitude"):
        evidence=[]
        for row in report["folds"]:
            models=row["baselines"].get(family,{}).get("models",{})
            paired=models.get("repair",{}).get("paired",{})
            def passes(metric):
                for name in ("old","intercept"):
                    v=paired.get(name,{})
                    b=v.get("brier",{});p=v.get("precision",{})
                    if b.get("delta") is None or p.get("delta") is None:return False
                    if metric=="brier" and not (b["delta"]<0 and b["holm"]<.05 and p["delta"]>=-.005):return False
                    if metric=="precision" and not (p["delta"]>0 and p["holm"]<.05 and b["delta"]<=.0002):return False
                return True
            evidence.append(dict(period=row["period"],brier=passes("brier"),precision=passes("precision")))
        decisions[family]=dict(folds=evidence,development_pass=bool(len(evidence)==2 and (all(q["brier"] for q in evidence) or all(q["precision"] for q in evidence))))
    report["decisions"]=decisions
    print("REPAIR_DECISIONS "+json.dumps(decisions),flush=True)
    (out/"repair_summary.json").write_text(json.dumps(clean(report),allow_nan=False,indent=2))
    for row in report["folds"]:
        short={**row,"baselines":{k:{**v,"models":{j:{**m,"metrics":{"top":m["metrics"]["top"],"auc":m["metrics"].get("auc"),"brier":m["metrics"].get("brier"),"average_precision":m["metrics"].get("average_precision")}} for j,m in v.get("models",{}).items()}} for k,v in row["baselines"].items()}}
        print("REPAIR_SUMMARY "+json.dumps(clean(dict(endpoint=kind,**short,holdout_read=False)),allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--endpoint",choices=["close","touch","trend"],required=True)
    args=a.parse_args();run(args.data,args.out,args.endpoint)
