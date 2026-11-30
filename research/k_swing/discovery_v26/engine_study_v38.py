"""V38 independent symbolic and policy discovery tracks."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .expression_v29 import normalize,LEAVES
from .net_indicator_v31 import fit as baseline_fit,predict as baseline_predict
from .residual_v36 import features,fit,predict,prior_mask
from .pool_v37 import diagnostic
from .engine_v38 import symbolic_fit,symbolic_predict,policy_fit,policy_predict,diagnose_failure
from .barrier_v35 import labels
from .expanded_study import load_market,PERIODS,YEARS,metrics,passes,clean
from .path_v28 import compute,residual
from .predictive import pvalue
from .liquidity_study import avg,holm
from .candidate_study import rank_ic
from .market_patterns import array_labels
from .barrier_backtest_v35 import run as simulate
from ..indicators_v26 import compute as old_compute
from ..pipeline import panel,config,signals

def diagnose(x,y,cost,years,eligible):
    daily=np.full((len(years),6),np.nan)
    denom=(eligible&np.isfinite(y)).sum(axis=1)
    for i in range(len(years)):
        mask=eligible[i]&np.isfinite(x[i])&np.isfinite(y[i])
        n=int(mask.sum())
        daily[i,4]=n/denom[i] if denom[i] else np.nan
        if n<100:continue
        a=x[i,mask];b=y[i,mask];c=cost[i,mask]
        if np.unique(a).size<2:continue
        daily[i,0]=rank_ic(a,b)
        top=rankdata(a)/n>.9
        if not top.any():continue
        daily[i,1]=avg(b[top])
        if np.isfinite(c[top]).all():daily[i,2]=avg((1+b[top])*c[top]-1)
        daily[i,3]=avg(b[top]<=-.05)
        daily[i,5]=avg(b[top]>=.05)
    out={}
    for period,(a,b) in PERIODS.items():
        d=daily[(years>=int(a[:4]))&(years<=int(b[:4]))]
        out[period]={"ic":avg(d[:,0]),"days":int(np.isfinite(d[:,0]).sum()),"p":float(pvalue(pd.Series(d[:,0]))),
                     "gross_top":avg(d[:,1]),"net_top":avg(d[:,2]),"downside":avg(d[:,3]),"coverage":avg(d[:,4]),"upside":avg(d[:,5])}
    return out

def run(root,out,method):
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
    ranks=normalize(raw,elig)
    extra=features(op,p.high.where(p.traded).div(scale),p.low.where(p.traded).div(scale),cl,q,ret,
                   raw["gap"],raw["intraday"],raw["shock"],raw["resid"])
    extra={k:v.where(elig).rank(axis=1,pct=True)-.5 for k,v in extra.items()}
    states=pd.DataFrame({"market5":m.rolling(5,min_periods=5).sum(),"market20":m.rolling(20,min_periods=20).sum(),
        "market_vol20":m.rolling(20,min_periods=20).std(ddof=0),
        "breadth":ret.gt(0).where(ret.notna()&elig).mean(axis=1)-.5})
    del raw,old,path,q,scale,ret,m
    dates=p.sessions[p.sessions.year>=2019];years=np.asarray(dates.year)
    if not len(years) or years.min()!=2019 or years.max()!=2024:raise ValueError("Unexpected calendar")
    e=elig.loc[dates];ea=e.to_numpy(dtype=bool)
    y=array_labels(op.loc[dates].to_numpy(),cl.loc[dates].to_numpy(),ea,years,10)
    hi=p.high.where(p.traded).div(p.factor.cumprod()).loc[dates].to_numpy(dtype=float)
    lo=p.low.where(p.traded).div(p.factor.cumprod()).loc[dates].to_numpy(dtype=float)
    op=op.loc[dates].to_numpy(dtype=float);cl=cl.loc[dates].to_numpy(dtype=float)
    q=turnover.loc[dates].to_numpy()
    slip=np.select([q>=10e9,q>=3e9],[.001,.002],default=.003)
    tax=np.full(len(dates),np.nan);tax[:-10]=[config.sell_tax(d) for d in dates[10:]]
    cost=(1-slip)*(1-config.COMMISSION-tax[:,None])/((1+slip)*(1+config.COMMISSION))
    cost[~np.isfinite(q)]=np.nan
    slip[~np.isfinite(q)]=np.nan
    actual_tax=np.array([config.sell_tax(d) for d in dates])
    targets,close_label,label_counts=labels(op,hi,lo,cl,p.open.loc[dates].to_numpy(),p.close.loc[dates].to_numpy(),p.base.loc[dates].to_numpy(),p.volume.loc[dates].to_numpy(),ea,years,slip,actual_tax)
    del q,slip,hi,lo
    feature_names=list(LEAVES)+list(states.columns)+list(extra)
    x=np.empty((*ea.shape,len(feature_names)),dtype=np.float64)
    for i,k in enumerate(LEAVES):x[:,:,i]=ranks[k].loc[dates].to_numpy(dtype=float)
    for i,k in enumerate(states.columns,len(LEAVES)):x[:,:,i]=states.loc[dates,k].to_numpy(dtype=float)[:,None]
    for i,k in enumerate(extra,16):x[:,:,i]=extra[k].loc[dates].to_numpy(dtype=float)
    del ranks,states,extra
    net=(1+y)*cost-1
    loss=np.where(np.isfinite(y),(y<=-.05).astype(float),np.nan)
    valid=np.isfinite(x)
    baseline=ea&valid[:,:,:16].all(-1)
    common=baseline&valid[:,:,16:].all(-1)
    coverage=[]
    for period,(a,b) in PERIODS.items():
        vm=(dates>=a)&(dates<=b)
        groups={"base":baseline,"all24":common}
        for j,k in enumerate(feature_names[16:],16):
            groups[k]=baseline&valid[:,:,j]
            groups["without_"+k]=baseline&valid[:,:, [i for i in range(16,24) if i!=j]].all(-1)
        for name,mask in groups.items():
            counts=mask[vm].sum(1)
            coverage.append(dict(period=period,group=name,rows=int(counts.sum()),days100=int((counts>=100).sum()),median_daily=float(np.median(counts))))
    print("COVERAGE_SUMMARY "+json.dumps(coverage),flush=True)
    del valid,baseline,groups

    target=targets[...,3]
    e_common=pd.DataFrame(common,index=dates,columns=e.columns)
    folds=[]
    for end,period in [(2020,"2021-2022"),(2022,"2023-2024")]:
        a,b=PERIODS[period];vm=(dates>=a)&(dates<=b)
        tm=prior_mask(years,end);inner=(years==end)&prior_mask(years,end+1)
        initial=fit(x[tm,:,:16],target[tm],common[tm])
        ib=predict(initial,x[inner,:,:16],common[inner])
        inner_base=diagnostic(ib,target[inner],common[inner])
        candidate=None;reason=None
        if method=="symbolic":
            model,audit=symbolic_fit(x[tm],target[tm],common[tm],feature_names)
            if audit["nodes"]<=15:
                candidate=symbolic_predict(model,x[inner],common[inner])
                if not np.isfinite(candidate[common[inner]]).all():candidate=None;reason="NONFINITE"
            else:reason="COMPLEXITY"
        else:
            selected,audit=policy_fit(x[tm],target[tm],common[tm],feature_names)
            audit["formula"]=selected
            if selected:candidate=policy_predict(selected,x[inner],common[inner],feature_names)
            else:reason="NO_TRAIN_CANDIDATE"
        inner_candidate=diagnostic(candidate,target[inner],common[inner]) if candidate is not None else None
        accepted=bool(inner_candidate is not None and inner_base["days"]>=100 and inner_candidate["days"]>=100
                      and inner_candidate["ic"]>0 and inner_candidate["net"]>=inner_base["net"]+.0002)
        if not accepted and reason is None:reason="INNER_GATE"
        train=prior_mask(years,end+1)
        final=fit(x[train,:,:16],target[train],common[train])
        base=predict(final,x[vm,:,:16],common[vm])
        scores={"B00":base}
        if accepted:
            v=symbolic_predict(model,x[vm],common[vm]) if method=="symbolic" else policy_predict(selected,x[vm],common[vm],feature_names)
            if np.isfinite(v[common[vm]]).all():scores["S38" if method=="symbolic" else "L38"]=v
            else:accepted=False;reason="NONFINITE_OUTER"
        row=dict(period=period,inner_base=inner_base,inner_candidate=inner_candidate,accepted=accepted,reason=reason,audit=audit,indicators={})
        for k,v in scores.items():
            delta=[]
            for z,bb,t,ee in zip(v,base,target[vm],common[vm]):
                ok=ee&np.isfinite(z)&np.isfinite(bb)&np.isfinite(t)
                delta.append(rank_ic(z[ok],t[ok])-rank_ic(bb[ok],t[ok]) if ok.sum()>=100 else np.nan)
            d=path_diagnostic(v,targets[vm],y[vm],common[vm]);d["paired_ic_delta"]=avg(np.asarray(delta))
            picks=signals.select(pd.DataFrame(v,index=dates[vm],columns=e.columns),e_common.loc[dates[vm]],20)
            met={}
            for scenario,settings in (("net",config.PRIMARY),("gross",config.GROSS)):
                res=simulate(p,picks,10,a,b,elig,turnover,settings,data_end=pd.Timestamp(b),research_end="2024-12-31",stop=.03)
                met[scenario]=metrics(res)
            row["indicators"][k]=dict(diagnostic=d,net=met["net"],gross=met["gross"],economic_pass=passes(met["net"]),
                failure=diagnose_failure(d,met["net"],met["gross"]))
        folds.append(row);print(method+" "+period+" complete",flush=True)
    report=clean(dict(status="DEVELOPMENT_ONLY",holdout_read=False,method=method,folds=folds))
    out.mkdir(parents=True,exist_ok=True)
    (out/"engine_summary.json").write_text(json.dumps(report,allow_nan=False,indent=2))
    compact=[dict(period=f["period"],formula=f["audit"]["formula"],accepted=f["accepted"],reason=f["reason"],inner_base=f["inner_base"],inner_candidate=f["inner_candidate"],
        indicators={k:dict(diagnostic=v["diagnostic"],economic_pass=v["economic_pass"],net_cagr=v["net"]["strategy_cagr_pct"],gross_cagr=v["gross"]["strategy_cagr_pct"],failure=v["failure"]) for k,v in f["indicators"].items()}) for f in folds]
    print("ENGINE_SUMMARY "+json.dumps(clean(dict(method=method,folds=compact,holdout_read=False)),allow_nan=False),flush=True)

def path_diagnostic(score,targets,close,eligible):
    rows=[]
    for s,t,c,e in zip(score,targets,close,eligible):
        ok=e&np.isfinite(s)&np.isfinite(t).all(-1)&np.isfinite(c)
        coverage=ok.sum()/e.sum() if e.sum() else np.nan
        if ok.sum()<100:continue
        z=s[ok];y=t[ok];cc=c[ok]
        if np.unique(z).size<2:continue
        top=rankdata(z)/len(z)>.9
        if not top.any():continue
        a=y[top]
        rows.append([rank_ic(z,y[:,3]),rank_ic(z,cc),a[:,3].mean(),a[:,0].mean(),a[:,1].mean(),a[:,2].mean(),(a[:,3]<=-.05).mean(),coverage])
    if not rows:return {"days":0}
    keys=("barrier_ic","close_ic","top_net","target_first","mfe","mae","downside","coverage")
    return dict(zip(keys,[avg(np.asarray(rows)[:,i]) for i in range(len(keys))]),days=len(rows))

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--method",choices=["symbolic","policy"],required=True)
    args=a.parse_args();run(args.data,args.out,args.method)
