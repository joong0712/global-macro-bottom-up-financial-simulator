"""V38 independent symbolic and policy discovery tracks."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .expression_v29 import normalize,LEAVES
from .net_indicator_v31 import fit as baseline_fit,predict as baseline_predict
from .residual_v36 import features,fit,predict,prior_mask
from .pool_v37 import diagnostic,holm
from .winner_v39 import event_labels,matched,event_metrics,p_two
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
    graw={"G01":ret.rolling(5,min_periods=5).sum(),"G02":ret.rolling(20,min_periods=20).sum(),
          "G03":ret.rolling(20,min_periods=20).sum()/ret.abs().rolling(20,min_periods=20).sum().where(lambda z:z>0),
          "G04":np.log(cl/p.high.where(p.traded).div(scale).rolling(20,min_periods=20).max()),
          "G05":np.log(q.rolling(5,min_periods=5).median()/q.rolling(20,min_periods=20).median()),
          "G06":np.log(ret.rolling(5,min_periods=5).std(ddof=0)/ret.rolling(20,min_periods=20).std(ddof=0).where(lambda z:z>0))}
    graw={k:v.replace([np.inf,-np.inf],np.nan) for k,v in graw.items()}
    vr=raw["vol20"].where(elig).rank(axis=1,pct=True)
    tr=turnover.where(elig).rank(axis=1,pct=True)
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
    gg=np.stack([graw[k].loc[dates].to_numpy(dtype=float) for k in graw],axis=-1)
    gr=np.stack([(graw[k].where(elig).rank(axis=1,pct=True)-.5).loc[dates].to_numpy(dtype=float) for k in graw],axis=-1)
    x=np.concatenate([x,gr],axis=-1);del gr,graw
    names=feature_names+["G%02d"%i for i in range(1,7)]
    v=vr.loc[dates].to_numpy();q=tr.loc[dates].to_numpy()
    signal=ea&np.isfinite(x).all(-1)&np.isfinite(gg).all(-1)&np.isfinite(v)&np.isfinite(q)
    if method=="trend":signal&=(gg[...,1]>=np.log(1.05))&(gg[...,2]>=.3)
    event,gross=event_labels(op,cl,p.open.loc[dates].to_numpy(),p.base.loc[dates].to_numpy(),signal,years,method)
    h=5 if method=="surge" else 20
    t=turnover.loc[dates].to_numpy()
    slip=np.select([t>=10e9,t>=3e9],[.001,.002],default=.003)
    tax=np.full(len(dates),np.nan);tax[:-h]=[config.sell_tax(d) for d in dates[h:]]
    ec=(1-slip)*(1-config.COMMISSION-tax[:,None])/((1+slip)*(1+config.COMMISSION))
    ec[~np.isfinite(t)]=np.nan
    event_net=(1+gross)*ec-1
    desc=[];raw_stats=[];counts=[];pv={}
    for period,(a,b) in PERIODS.items():
        vm=(dates>=a)&(dates<=b);idx=np.flatnonzero(vm)
        dif=np.full((len(idx),30),np.nan);unmatched=dif.copy()
        rawwin=np.full((len(idx),6),np.nan);rawlose=rawwin.copy();ne=nm=0
        for j,i in enumerate(idx):
            row=matched(x[i],gg[i],event[i],v[i],q[i],signal[i])
            if row is None:continue
            dif[j]=row["diff"];unmatched[j]=row["unmatched"];rawwin[j]=row["raw_win"];rawlose[j]=row["raw_control"];nm+=row["matched_events"]
        ne=int(np.sum(event[vm]==1));obs=int(np.isfinite(event[vm]).sum());n_signal=int(signal[vm].sum())
        counts.append(dict(period=period,eligible=int(ea[vm].sum()),signal_rows=n_signal,observable=obs,events=ne,matched_events=nm,rate=ne/obs if obs else None,matched_days=int(np.isfinite(dif[:,0]).sum())))
        for j,k in enumerate(names):
            key=period+":"+k;pvalue_=1. if 12<=j<16 else p_two(dif[:,j]);pv[key]=pvalue_
            row=dict(period=period,feature=k,matched_diff=avg(dif[:,j]),unmatched_diff=avg(unmatched[:,j]),days=int(np.isfinite(dif[:,j]).sum()),p=pvalue_,informative=not 12<=j<16)
            if j>=24:row.update(raw_event=avg(rawwin[:,j-24]),raw_control=avg(rawlose[:,j-24]))
            desc.append(row)
    hp=holm(pv)
    for z in desc:z["holm"]=hp[z["period"]+":"+z["feature"]]
    out.mkdir(parents=True,exist_ok=True)
    (out/"winner_descriptive.json").write_text(json.dumps(clean(dict(method=method,counts=counts,contrasts=desc,holdout_read=False)),allow_nan=False,indent=2))
    print("WINNER_DESCRIPTIVE "+json.dumps(clean(dict(method=method,counts=counts,contrasts=desc)),allow_nan=False),flush=True)
    folds=[];e_common=pd.DataFrame(signal,index=dates,columns=e.columns)
    for end,period in [(2020,"2021-2022"),(2022,"2023-2024")]:
        a,b=PERIODS[period];vm=(dates>=a)&(dates<=b)
        tm=prior_mask(years,end,h=20);inner=(years==end)&prior_mask(years,end+1,h=20)
        train=prior_mask(years,end+1,h=20)
        sample_days=int(((signal[tm]&np.isfinite(event[tm])).sum(1)>=100).sum())
        inner_days=int(((signal[inner]&np.isfinite(event[inner])).sum(1)>=100).sum())
        if sample_days<100 or inner_days<100:
            folds.append(dict(period=period,abstained="INSUFFICIENT_SAMPLE",train_days=sample_days,inner_days=inner_days,audits={},indicators={}))
            continue
        base=fit(x[tm,:,:16],event[tm],signal[tm])
        ib=np.clip(predict(base,x[inner,:,:16],signal[inner]),0,1)
        baseline=event_metrics(ib,event[inner],gross[inner],event_net[inner],signal[inner])
        final=fit(x[train,:,:16],event[train],signal[train])
        expanded=fit(x[train],event[train],signal[train])
        scores={"W16":np.clip(predict(final,x[vm,:,:16],signal[vm]),0,1),
                "W30":np.clip(predict(expanded,x[vm],signal[vm]),0,1)}
        audits={}
        def gate(d):
            return d.get("days",0)>=100 and baseline.get("days",0)>=100 and d["event_ic"]>0 and d["top_event_rate"]>=baseline["top_event_rate"]+.005
        sm,sa=symbolic_fit(x[tm],event[tm],signal[tm],names)
        si=symbolic_predict(sm,x[inner],signal[inner])
        sd=event_metrics(si,event[inner],gross[inner],event_net[inner],signal[inner])
        accepted=sa["nodes"]<=15 and np.isfinite(si[signal[inner]]).all() and gate(sd)
        audits["symbolic"]=dict(formula=sa["formula"],nodes=sa["nodes"],inner=sd,accepted=accepted)
        if accepted:
            sp=symbolic_predict(sm,x[vm],signal[vm])
            if np.isfinite(sp[signal[vm]]).all():scores["WS"]=sp
            else:audits["symbolic"]["accepted"]=False
        sel,pa=policy_fit(x[tm,:,:24],event[tm],signal[tm],feature_names)
        pdg={}
        if sel:
            pp=policy_predict(sel,x[inner,:,:24],signal[inner],feature_names)
            pdg=event_metrics(pp,event[inner],gross[inner],event_net[inner],signal[inner])
        accepted=bool(sel and gate(pdg))
        audits["policy"]=dict(formula=sel,inner=pdg,accepted=accepted,trials=pa["trials"])
        if accepted:scores["WP"]=policy_predict(sel,x[vm,:,:24],signal[vm],feature_names)
        row=dict(period=period,inner_base=baseline,audits=audits,indicators={})
        for k,s in scores.items():
            if not np.array_equal(np.isfinite(s),signal[vm]):raise ValueError("Prediction coverage mismatch")
            prob=k in ("W16","W30");constant=(final if k=="W16" else expanded)["intercept"] if prob else None
            d=event_metrics(s,event[vm],gross[vm],event_net[vm],signal[vm],prob=prob,constant=constant)
            bd=path_diagnostic(s,targets[vm],y[vm],signal[vm])
            picks=signals.select(pd.DataFrame(s,index=dates[vm],columns=e.columns),e_common.loc[dates[vm]],20)
            met={}
            for scenario,settings in (("net",config.PRIMARY),("gross",config.GROSS)):
                res=simulate(p,picks,10,a,b,elig,turnover,settings,data_end=pd.Timestamp(b),research_end="2024-12-31",stop=.03)
                met[scenario]=metrics(res)
            row["indicators"][k]=dict(event=d,barrier=bd,net=met["net"],gross=met["gross"],economic_pass=passes(met["net"]),failure=diagnose_failure(bd,met["net"],met["gross"]))
        folds.append(row);print(method+" "+period+" complete",flush=True)
    report=clean(dict(status="DEVELOPMENT_ONLY",holdout_read=False,method=method,counts=counts,contrasts=desc,folds=folds))
    out.mkdir(parents=True,exist_ok=True)
    (out/"winner_summary.json").write_text(json.dumps(report,allow_nan=False,indent=2))
    compact=[dict(period=f["period"],abstained=f.get("abstained"),train_days=f.get("train_days"),inner_days=f.get("inner_days"),audits={k:{j:v for j,v in a.items() if j!="trials"} for k,a in f["audits"].items()},indicators={k:dict(event=v["event"],net_cagr=v["net"]["strategy_cagr_pct"],gross_cagr=v["gross"]["strategy_cagr_pct"],failure=v["failure"],economic_pass=v["economic_pass"]) for k,v in f["indicators"].items()}) for f in folds]
    print("WINNER_SUMMARY "+json.dumps(clean(dict(method=method,counts=counts,contrasts=desc,folds=compact,holdout_read=False)),allow_nan=False),flush=True)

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
    a.add_argument("--method",choices=["surge","trend"],required=True)
    args=a.parse_args();run(args.data,args.out,args.method)
