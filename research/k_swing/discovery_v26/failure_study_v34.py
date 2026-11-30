"""V34 failure attribution and fixed stop sensitivity."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .expression_v29 import normalize,LEAVES
from .net_indicator_v31 import fit as baseline_fit,predict as baseline_predict
from .distribution_v32 import fit,predict,calibration
from .expanded_study import load_market,PERIODS,YEARS,metrics,passes,clean
from .path_v28 import compute,residual
from .predictive import pvalue
from .liquidity_study import avg,holm
from .candidate_study import rank_ic
from .market_patterns import array_labels
from .stop_backtest_v34 import run as simulate
from .liquidity_v27 import compute as liquidity_compute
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
    liq=liquidity_compute(op,cl,q,elig)
    fixed={**{k:old[k].where(elig) for k in ('K01','K02')},**{k:liq[k] for k in ('L01','L02')},**path}
    del liq
    vol=ret.rolling(20,min_periods=20).std(ddof=0).where(elig).rank(axis=1,pct=True)
    regime=m.rolling(20,min_periods=20).sum()
    raw={"ret":ret,"gap":np.log(op.where(op>0)/cl.shift(1).where(cl.shift(1)>0)),
         "intraday":np.log(cl.where(cl>0)/op.where(op>0)),
         "shock":np.log(q/q.shift(1).rolling(20,min_periods=20).median()),
         "range":np.log(p.high.where(p.traded&p.high.gt(0))/p.low.where(p.traded&p.low.gt(0))),
         "vol20":ret.rolling(20,min_periods=20).std(ddof=0),"resid":residual(ret,m),
         "K02":old["K02"],**{k:path[k] for k in ("P02","P03","P04","P06")}}
    ranks=normalize(raw,elig)
    states=pd.DataFrame({"market5":m.rolling(5,min_periods=5).sum(),"market20":m.rolling(20,min_periods=20).sum(),
        "market_vol20":m.rolling(20,min_periods=20).std(ddof=0),
        "breadth":ret.gt(0).where(ret.notna()&elig).mean(axis=1)-.5})
    del raw,old,path,q,scale,ret,m
    dates=p.sessions[p.sessions.year>=2019];years=np.asarray(dates.year)
    if not len(years) or years.min()!=2019 or years.max()!=2024:raise ValueError("Unexpected calendar")
    e=elig.loc[dates];ea=e.to_numpy(dtype=bool)
    y=array_labels(op.loc[dates].to_numpy(),cl.loc[dates].to_numpy(),ea,years,10)
    op=op.loc[dates].to_numpy(dtype=float);cl=cl.loc[dates].to_numpy(dtype=float)
    q=turnover.loc[dates].to_numpy()
    slip=np.select([q>=10e9,q>=3e9],[.001,.002],default=.003)
    tax=np.full(len(dates),np.nan);tax[:-10]=[config.sell_tax(d) for d in dates[10:]]
    cost=(1-slip)*(1-config.COMMISSION-tax[:,None])/((1+slip)*(1+config.COMMISSION))
    cost[~np.isfinite(q)]=np.nan
    del q,slip
    feature_names=list(LEAVES)+list(states.columns)
    x=np.empty((*ea.shape,len(feature_names)),dtype=np.float64)
    for i,k in enumerate(LEAVES):x[:,:,i]=ranks[k].loc[dates].to_numpy(dtype=float)
    for i,k in enumerate(states.columns,len(LEAVES)):x[:,:,i]=states.loc[dates,k].to_numpy(dtype=float)[:,None]
    del ranks,states
    net=(1+y)*cost-1
    loss=np.where(np.isfinite(y),(y<=-.05).astype(float),np.nan)
    scores={k:v.loc[dates].to_numpy(dtype=float) for k,v in fixed.items()}
    del fixed
    for k in ("N03","N04","N05","N06"):scores[k]=np.full(ea.shape,np.nan)
    for train,test in [(["2019-2020"],"2021-2022"),(["2019-2020","2021-2022"],"2023-2024")]:
        tm=dates<=PERIODS[train[-1]][1]
        a,b=PERIODS[test];vm=(dates>=a)&(dates<=b)
        model=fit(x[tm],y[tm],net[tm],ea[tm],"tree")
        pred,_=predict(model,x[vm],ea[vm])
        base=baseline_fit(x[tm],net[tm],loss[tm],ea[tm])
        bs,_=baseline_predict(base,x[vm])
        scores["N03"][vm]=np.where(ea[vm],bs["N03"],np.nan)
        for k in ("N04","N05","N06"):scores[k][vm]=pred[k]
    del x,model,base,pred,bs,net,loss
    if method=="diagnostic":
        v=vol.loc[dates].to_numpy(dtype=float)
        rg=regime.loc[dates].to_numpy(dtype=float)
        strata={"all":np.ones(ea.shape,dtype=bool),"low":v<=1/3,"middle":(v>1/3)&(v<=2/3),"high":v>2/3}
        q=turnover.loc[dates].to_numpy()
        slip=np.select([q>=10e9,q>=3e9],[.001,.002],default=.003)
        rows=[]
        for h in (1,3,5,10,20):
            yy=array_labels(op,cl,ea,years,h)
            tax=np.full(len(dates),np.nan);tax[:-h]=[config.sell_tax(d) for d in dates[h:]]
            cc=(1-slip)*(1-config.COMMISSION-tax[:,None])/((1+slip)*(1+config.COMMISSION))
            cc[~np.isfinite(q)]=np.nan
            for k,s in scores.items():
                for label,mask in strata.items():
                    d=detail(s,yy,cc,years,ea&mask)
                    for period,z in d.items():
                        if k.startswith("N") and period=="2019-2020":continue
                        rows.append(dict(indicator=k,horizon=h,group=label,period=period,**z))
                if h==10:
                    for label,dm in (("up",rg>.02),("down",rg<-.02),("sideways",np.isfinite(rg)&(np.abs(rg)<=.02))):
                        d=detail(s[dm],yy[dm],cc[dm],years[dm],ea[dm])
                        for period,z in d.items():
                            if k.startswith("N") and period=="2019-2020":continue
                            rows.append(dict(indicator=k,horizon=h,group=label,period=period,**z))
            print(f"failure audit H{h} complete",flush=True)
        report=clean({"method":method,"holdout_read":False,"rows":rows})
        out.mkdir(parents=True,exist_ok=True)
        (out/"failure_summary.json").write_text(json.dumps(report,allow_nan=False,indent=2))
        compact=[z for z in rows if z["horizon"]==10 and z["group"] in ("all","high") and z["period"]=="2023-2024"]
        print("FAILURE_SUMMARY "+json.dumps(clean({"rows":len(rows),"selected":compact,"holdout_read":False}),allow_nan=False),flush=True)
    else:
        rows=[]
        for k in ("K02","P02","P06","N04","N05","N03"):
            for period in ("2021-2022","2023-2024"):
                a,b=PERIODS[period];vm=(dates>=a)&(dates<=b)
                picks=signals.select(pd.DataFrame(scores[k][vm],index=dates[vm],columns=e.columns),e.loc[dates[vm]],20)
                for scenario,stop,settings in (("base",None,config.PRIMARY),("gross",None,config.GROSS),("stop3",.03,config.PRIMARY),("stop5",.05,config.PRIMARY)):
                    result=simulate(p,picks,10,a,b,elig,turnover,settings,data_end=pd.Timestamp(b),research_end="2024-12-31",stop=stop)
                    met=metrics(result)
                    loss=result.trades.loc[result.trades.gross_return<0,"gross_return"] if len(result.trades) else pd.Series(dtype=float)
                    rows.append(dict(indicator=k,period=period,scenario=scenario,mean_gross_loss=avg(loss),metrics=met,economic_pass=passes(met)))
                print(f"stop audit {k} {period} complete",flush=True)
        out.mkdir(parents=True,exist_ok=True)
        (out/"stop_summary.json").write_text(json.dumps(clean({"method":method,"holdout_read":False,"rows":rows}),allow_nan=False,indent=2))
        compact=[{**{k:v for k,v in z.items() if k!="metrics"},"metrics":{k:z["metrics"][k] for k in ("strategy_cagr_pct","strategy_mdd_pct","trade_mean_gross_pct","trade_mean_net_pct","cost_per_trade_pct","counters")}} for z in rows]
        print("STOP_SUMMARY "+json.dumps(clean({"rows":len(rows),"results":compact,"holdout_read":False}),allow_nan=False),flush=True)

def detail(s,y,cost,years,eligible):
    daily=np.full((len(years),10),np.nan)
    for i in range(len(years)):
        m=eligible[i]&np.isfinite(s[i])&np.isfinite(y[i])
        daily[i,9]=m.sum()
        if m.sum()<100:continue
        a=s[i,m];b=y[i,m];c=cost[i,m]
        if np.unique(a).size<2:continue
        daily[i,0]=rank_ic(a,b)
        top=rankdata(a)/len(a)>.9
        z=b[top]
        if not len(z):continue
        daily[i,1]=avg(z)
        if np.isfinite(c[top]).all():daily[i,2]=avg((1+z)*c[top]-1)
        daily[i,3]=avg(z>=.05);daily[i,4]=avg(z<=-.05)
        daily[i,5]=avg(z[z>0]);daily[i,6]=avg(z[z<0])
        daily[i,7]=len(z)
        daily[i,8]=avg(b)
    out={}
    for period,(a,b) in PERIODS.items():
        d=daily[(years>=int(a[:4]))&(years<=int(b[:4]))]
        out[period]=dict(zip(("ic","gross","net","up","down","mean_positive","mean_negative","mean_top_count","universe_mean"),[avg(d[:,j]) for j in range(9)]),days=int(np.isfinite(d[:,0]).sum()),paired_rows=int(np.nansum(d[:,9])))
    return out

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--method",choices=["diagnostic","stop"],required=True)
    args=a.parse_args();run(args.data,args.out,args.method)
