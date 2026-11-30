"""Pure pattern signals, generic liquidity priority; no trained scores."""
import argparse,hashlib,json
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from .expanded_study import clean
from .dante_v428 import patterns
from .compact_uptrend_v425 import audit
from .swing_execution_v429 import simulate
from ..pipeline import panel,config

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

DAY_ONLY={"odori","gap_odori","256_cross","256_support"}
CONTROLS={"any_pattern","two_patterns","generic_break20"}
def picks_for(mask,eligible,turn):
    out=[]
    for a,e,t in zip(mask,eligible,turn):
        ix=np.flatnonzero(a&e&np.isfinite(t))
        out.append(ix[np.argsort(-t[ix],kind="stable")[:3]])
    return out

def run(root,out):
    p,source=load_2026(root)
    scale=p.factor.cumprod()
    tail=p.sessions[-1000:]
    dates=p.sessions[p.sessions.year==2026]
    e=panel.universe(p,config.PRIMARY).loc[dates].to_numpy(bool)
    turn=panel.average_turnover(p).loc[dates].to_numpy(float)
    c=p.close.where(p.traded).div(scale).loc[tail]
    o=p.open.where(p.traded).div(scale).loc[tail]
    h=p.high.where(p.traded).div(scale).loc[tail]
    l=p.low.where(p.traded).div(scale).loc[tail]
    v=p.volume.where(p.traded).mul(scale).loc[tail]
    masks=patterns(c,o,h,l,v)
    o,h,l,c=[a.loc[dates].to_numpy(float) for a in (o,h,l,c)]
    ro=p.open.loc[dates].to_numpy(float);rc=p.close.loc[dates].to_numpy(float);bp=p.base.loc[dates].to_numpy(float)
    y=np.full(c.shape,np.nan);d=y.copy()
    for i in range(len(dates)-5):
        aa=h[i+1:i+6];bb=l[i+1:i+6]
        ok=e[i]&np.isfinite(aa).all(0)&np.isfinite(bb).all(0)&(bb>0).all(0)
        y[i,ok]=(aa[:,ok].max(0)>=c[i,ok]*1.1);d[i,ok]=(bb[:,ok].min(0)<=c[i,ok]*.9)
    out.mkdir(parents=True,exist_ok=True)
    report=dict(start=str(dates[0].date()),as_of=str(dates[-1].date()),sessions=len(dates),source=source,forecast={},portfolios={},custom_model=False,day_status="blocked_missing_real_intraday_data")
    for name,mask in masks.items():
        if name in DAY_ONLY|CONTROLS:continue
        picks=picks_for(mask.loc[dates].to_numpy(bool),e,turn)
        a,_=audit(picks,y,d);report["forecast"][name]=a
        print("DANTE_ONLY_FORECAST "+json.dumps(clean(dict(tag=name,**a)),allow_nan=False),flush=True)
        for entry,holding,stop,target in product(("next_open","confirmed_open"),(5,10,20),(.03,.05),(.05,.10,.15)):
            tag=f"{name}:{entry}:{holding}:{stop}:{target}"
            result,nav,trades=simulate(dates,p.close.columns,picks,o,h,l,c,ro,rc,bp,turn,entry,target,stop=stop,holding=holding)
            report["portfolios"][tag]=result
            print("DANTE_ONLY_PORTFOLIO "+json.dumps(clean(dict(tag=tag,**result)),allow_nan=False),flush=True)
    (out/"dante_only_summary.json").write_text(json.dumps(clean(report),allow_nan=False,indent=2))
    print("DANTE_ONLY_META "+json.dumps(clean({k:v for k,v in report.items() if k not in ("source","forecast","portfolios")}),allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    args=a.parse_args();run(args.data,args.out)
