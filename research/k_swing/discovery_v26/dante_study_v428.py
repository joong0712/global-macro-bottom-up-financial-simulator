"""2026 retrospective public-source-inspired strategy library. No live orders."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from itertools import chain
from .expanded_study import clean
from .path_v28 import residual,div,roll
from .residual_v36 import features,prior_mask
from .direction_path_v41 import signed_features,fit_binary,predict_binary
from .stage_v43 import stage_features
from .formula_v45 import LEAVES45
from .probability_v46 import paths,labels,selected_indices
from .fibonacci_v423 import fib_grid
from .grid_v422 import grid,design,correct
from .technical_v420 import funnel,ranking
from .pattern_v413 import fit_medians,features as pattern_features,fit_high,apply_high
from .specialists_v412 import split
from .repair_v411 import weak_features,fit_offset
from .direction_policy_v417 import daily_events
from .execution_v424 import simulate
from .compact_uptrend_v425 import select,audit,comparison
from .long_alignment_v426 import filters,filter_first
from .dante_v428 import patterns,standalone
from ..pipeline import panel,config

CONV=("bb_expand:3:4","volume_break:2:4","rsi_cross:5","macd_zero:1","cmf_cross:1","sma_close:0")
FIB=("fib_extension2:1:1","fib_extension3:0:2")
CUTOFF=pd.Timestamp("2026-11-30")
def load_2026(root):
    expected=[root/f"marcap-{y}.parquet" for y in range(2017,2027)]
    if sorted(root.glob("*.parquet"))!=expected:raise ValueError("Unexpected files")
    frames=[];audit={}
    for year,path in zip(range(2017,2027),expected):
        a=pd.read_parquet(path,columns=list(panel.RAW_COLUMNS))
        d=pd.to_datetime(a.Date,errors="raise")
        if a.empty or d.isna().any() or not d.dt.year.eq(year).all():raise ValueError("Year mismatch")
        a["Date"]=d.dt.normalize()
        a=a.loc[(a.Date<=CUTOFF)&a.Market.isin(["KOSPI","KOSDAQ"])].copy()
        if a.empty:raise ValueError("Missing usable year")
        a["Code"]=a.Code.astype(str)
        with path.open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
        audit[str(year)]=dict(rows=len(a),min=str(a.Date.min().date()),max=str(a.Date.max().date()),sha256=sha)
        frames.append(a)
    raw=pd.concat(frames,ignore_index=True)
    if raw.duplicated(["Date","Code"]).any():raise ValueError("Duplicate data")
    return panel.build_panel(raw),audit

def p02(op,cl,q,elig):
    valid=op.gt(0)&cl.gt(0)&q.gt(0)&np.isfinite(op)&np.isfinite(cl)&np.isfinite(q)
    c=cl.where(valid);a=q.where(valid);r=np.log(div(c,c.shift(1)))
    shock=np.log(div(a,roll(a.shift(1),20,"median"))).clip(lower=0)
    return (-roll(r*shock,5,"mean")).where(elig).replace([np.inf,-np.inf],np.nan)

def run(root,out):
    h=5
    p,source=load_2026(root);elig=panel.universe(p,config.PRIMARY);turnover=panel.average_turnover(p)
    scale=p.factor.cumprod()
    op=p.open.where(p.traded).div(scale);cl=p.close.where(p.traded).div(scale)
    q=p.amount.where(p.traded & p.amount.gt(0))
    ret=np.log(cl.where(cl>0)).diff();m=ret.where(elig).mean(axis=1)
    path={"P02":p02(op,cl,q,elig),"P03":None,"P04":None,"P06":None}
    raw={"ret":ret,"gap":np.log(op.where(op>0)/cl.shift(1).where(cl.shift(1)>0)),
         "intraday":np.log(cl.where(cl>0)/op.where(op>0)),
         "shock":np.log(q/q.shift(1).rolling(20,min_periods=20).median()),
         "range":np.log(p.high.where(p.traded&p.high.gt(0))/p.low.where(p.traded&p.low.gt(0))),
         "vol20":ret.rolling(20,min_periods=20).std(ddof=0),"resid":residual(ret,m),
         **{k:path[k] for k in ("P02","P03","P04","P06")}}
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
    if not len(years) or years.min()!=2019 or years.max()!=2026:raise ValueError("Unexpected calendar")
    e=elig.loc[dates].to_numpy(bool)
    raw_features={**raw,**extra,**graw,**draw,**lraw}
    x=np.stack([(raw_features[k].where(elig).rank(axis=1,pct=True)-.5).loc[dates].to_numpy(dtype=np.float32) for k in LEAVES45],axis=-1)
    prior_trend=((graw["G02"]>=np.log(1.05))&(graw["G03"]>=.3)).loc[dates].to_numpy(bool)
    turn=(turnover.where(elig).rank(axis=1,pct=True)-.5).loc[dates].to_numpy(dtype=np.float32)
    vol=x[...,LEAVES45.index('vol20')]
    signal=e&np.isfinite(x).all(-1)&np.isfinite(turn)
    dev=years<=2024
    pp=paths(cl.loc[dates[dev]].to_numpy(float),op.loc[dates[dev]].to_numpy(float),
             p.high.where(p.traded).div(scale).loc[dates[dev]].to_numpy(float),
             p.low.where(p.traded).div(scale).loc[dates[dev]].to_numpy(float),signal[dev],years[dev],h)
    wr=weak_features(ret,op,cl,p.high.where(p.traded).div(scale),p.low.where(p.traded).div(scale),q,m,raw["shock"])
    wn=list(wr)
    w=np.stack([(wr[k].where(elig).rank(axis=1,pct=True)-.5).loc[dates].to_numpy(dtype=np.float32) for k in wn],axis=-1)
    market20=m.rolling(20,min_periods=20).sum().loc[dates].to_numpy()
    marketvol=m.rolling(20,min_periods=20).std(ddof=0).loc[dates].to_numpy()
    names=[];meta=[];rows=[]
    volume=p.volume.where(p.traded).mul(scale)
    for group,sub,coord,name,feature in chain(grid(cl,p.high.where(p.traded).div(scale),p.low.where(p.traded).div(scale),volume),fib_grid(cl,p.high.where(p.traded).div(scale),p.low.where(p.traded).div(scale))):
        if name not in CONV+FIB:continue
        meta.append(dict(family=group,sub=sub,coord=coord,name=name));names.append(name)
        rows.append(feature.loc[dates].to_numpy(dtype=np.int8))
    tx=np.stack(rows,axis=-1);del rows,feature,volume
    nf=len(names)
    regime=np.where(market20>.03,1,np.where(market20<-.03,-1,0));market_known=np.isfinite(market20)
    del wr,raw_features,raw,extra,graw,draw,lraw,path,ret,m,q,elig

    y0,d0=labels(pp,"touch",.10)
    train=prior_mask(years,2022,h=20);cm=(years==2022)&prior_mask(years,2023,h=20);vm=years==2026
    assert not (train&vm).any() and not (cm&vm).any()
    y=np.full(signal.shape,np.nan);y[dev]=y0
    mag=vol+x[...,LEAVES45.index("range")]
    et=signal[train];ec=signal[cm];ee=signal[vm]
    xx=mag[...,None];base=fit_binary(xx[train],y[train],et,100)
    pc=predict_binary(base,xx[cm],ec);pe=predict_binary(base,xx[vm],ee)
    w=w[...,[wn.index(k) for k in ("W01","W05","W07")]]
    med=fit_medians(w[train],et)
    xc=pattern_features(x[cm],w[cm],med);xe=pattern_features(x[vm],w[vm],med)
    beta,high_info=fit_high(pc,y[cm],xc[...,20:],ec,100)
    if beta is None:raise ValueError("High fit failed")
    hi,_=split(pe,ee,100);pbase=apply_high(pe,xe[...,20:],ee,hi,beta)
    tc=funnel(pc,ec);te=funnel(pbase,ee)
    models={"high":pbase};fits={"high":high_info}
    for k,terms in (("conventional",CONV),("mixed",CONV+FIB)):
        ids=[(names.index(n),) for n in terms]
        z=design(tx[cm],ids);beta,info=fit_offset(pc,y[cm],tc,z,5)
        if beta is None:raise ValueError(k+" fit failed")
        fits[k]={**info,"terms":terms}
        zo=design(tx[vm],ids)
        models[k]=ranking(correct(pbase,zo,ee,te,beta,.5),ee,te)
        if k=="mixed":mixed_full=correct(pbase,zo,ee,ee,beta,.5)
        del zo
    # All fit calls above are past-only; 2026 labels below are separate diagnostics.
    dates26=dates[vm];adjhi=p.high.where(p.traded).div(scale).loc[dates26].to_numpy(float)
    adjlo=p.low.where(p.traded).div(scale).loc[dates26].to_numpy(float)
    adjcl=cl.loc[dates26].to_numpy(float);adjop=op.loc[dates26].to_numpy(float)
    yu=np.full(ee.shape,np.nan);yd=yu.copy()
    for i in range(len(dates26)-5):
        a=adjhi[i+1:i+6];b=adjlo[i+1:i+6];c=adjcl[i+1:i+6];o=adjop[i+1:i+6]
        valid=ee[i]&np.isfinite(a).all(0)&np.isfinite(b).all(0)&np.isfinite(c).all(0)&np.isfinite(o).all(0)&(a>=np.maximum(c,o)).all(0)&(b<=np.minimum(c,o)).all(0)&(b>0).all(0)
        yu[i,valid]=(a[:,valid].max(0)>=1.1*adjcl[i,valid]);yd[i,valid]=(b[:,valid].min(0)<=.9*adjcl[i,valid])
    # 1000-session causal tail covers all registered pattern windows and 2026.
    tail=cl.iloc[-1000:];idx=tail.index
    masks={k:v.loc[dates26].to_numpy(bool) for k,v in patterns(tail,op.loc[idx],p.high.where(p.traded).div(scale).loc[idx],p.low.where(p.traded).div(scale).loc[idx],p.volume.where(p.traded).mul(scale).loc[idx]).items()}
    long_mask=filters(tail,panel.universe(p,config.PRIMARY).loc[idx])["long_compact15_price"].loc[dates26].to_numpy(bool)
    report=dict(retrospective=True,source=source,as_of=str(dates26[-1].date()),start=str(dates26[0].date()),sessions=len(dates26),fits=fits,forecast={},portfolios={},warmup_2025_only=True,holdout_read=True)
    out.mkdir(parents=True,exist_ok=True)
    rawop=p.open.loc[dates26].to_numpy(float);rawcl=p.close.loc[dates26].to_numpy(float);basepx=p.base.loc[dates26].to_numpy(float)
    turn26=turnover.loc[dates26].to_numpy(float)
    original=[selected_indices(z,e,.01) if e.sum()>=100 else np.array([],int) for z,e in zip(models["mixed"],ee)]
    base_audit,base_rows=audit(original,yu,yd)
    scenarios={"mixed":(original,"mixed"),"long_control":(filter_first(pbase,mixed_full,ee,long_mask),"mixed")}
    report["filter_diagnostics"]={}
    for name,mask in masks.items():
        report["filter_diagnostics"][name]=dict(eligible=int((ee&mask).sum()),long_eligible=int((ee&mask&long_mask).sum()))
        scenarios[name+"_alone"]=(standalone(turn26,pbase,ee,mask),"pattern")
        scenarios[name+"_kswing"]=(filter_first(pbase,mixed_full,ee,mask),"mixed")
        scenarios[name+"_long"]=(filter_first(pbase,mixed_full,ee,mask&long_mask),"mixed")
    for k,(picks,parent) in scenarios.items():
        a,rows=audit(picks,yu,yd)
        report["forecast"][k]={**a,"parent":parent,"paired_vs_mixed":comparison(rows,base_rows)}
        for entry in ("next_open","confirmed_open"):
            for target in (.05,.10):
                tag=f"{k}:{entry}:{target}"
                result,nav,trades=simulate(dates26,p.close.columns,picks,adjop,adjhi,adjlo,adjcl,rawop,rawcl,basepx,turn26,entry,target)
                report["portfolios"][tag]=result
                nav.to_csv(out/(tag.replace(":","_")+"_nav.csv"),index=False)
                trades.to_csv(out/(tag.replace(":","_")+"_trades.csv"),index=False)
    (out/"dante_summary.json").write_text(json.dumps(clean(report),allow_nan=False,indent=2))
    print("DANTE_META "+json.dumps(clean({k:v for k,v in report.items() if k not in ("portfolios","forecast","filter_diagnostics","source","fits")}),allow_nan=False),flush=True)
    for k,v in report["forecast"].items():print("DANTE_FORECAST "+json.dumps(clean(dict(tag=k,**v)),allow_nan=False),flush=True)
    for k,v in report["portfolios"].items():print("DANTE_PORTFOLIO "+json.dumps(clean(dict(tag=k,**v)),allow_nan=False),flush=True)
    for k,v in report["filter_diagnostics"].items():print("DANTE_FILTER "+json.dumps(clean(dict(tag=k,**v)),allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    args=a.parse_args();run(args.data,args.out)
