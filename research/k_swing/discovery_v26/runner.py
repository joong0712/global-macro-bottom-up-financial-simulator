"""Exploratory runner; caller supplies screened, aligned, private data."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from .common import validate, blocks
from . import redundancy, patterns, predictive, incremental
from ..indicators_v26 import compute

def flatten(frame):
    if not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError('Duplicate panel axes')
    return pd.Series(frame.to_numpy().reshape(-1), index=pd.MultiIndex.from_product([frame.index,frame.columns],names=['date','ticker']))

def labels(open_,close,eligible):
    if not open_.index.equals(close.index) or not open_.columns.equals(close.columns) or not eligible.index.equals(close.index) or not eligible.columns.equals(close.columns):
        raise ValueError("Unaligned panel")
    if not close.index.is_unique or not close.index.is_monotonic_increasing or close.index.max()>=pd.Timestamp("2023-01-01"):
        raise ValueError("Invalid sessions")
    out={}
    for h in (1,3,5,10,20):
        y=close.shift(-h).div(open_.shift(-1).where(open_.shift(-1)>0))-1
        dates=pd.Series(close.index,index=close.index)
        end=dates.shift(-h)
        block=(dates.dt.year-2019)//2
        same=block.eq((end.dt.year-2019)//2)&dates.dt.year.between(2019,2022)
        out[h]=flatten(y.where(eligible).loc[same])
    return pd.DataFrame(out).rename_axis(index=["date","ticker"])

def quantiles(f,t):
    rows=[]
    for col in f:
        for h in t:
            z=pd.concat([f[col].rename("x"),t[h].rename("y")],axis=1).dropna()
            for day,g in z.groupby(level="date"):
                if len(g)<100:continue
                q=np.ceil(g.x.rank(method="average",pct=True)*10).astype(int)
                for dec,v in g.groupby(q):
                    rows.append((day,col,h,dec,len(v),v.y.mean(),(v.y<=-.05).mean()))
    return pd.DataFrame(rows,columns=["date","feature","horizon","decile","n","mean_return","downside"])

def run(close,open_,amount,market,eligible,legacy,baseline_controls):
    legacy=validate(legacy); baseline_controls=validate(baseline_controls)
    t=validate(labels(open_,close,eligible))
    def make(n):
        return {f"{k}_{n}":flatten(v.where(eligible)) for k,v in compute(close,amount,market,n).items()}
    with ThreadPoolExecutor(max_workers=4) as pool:
        f=pd.DataFrame({k:v for d in pool.map(make,(5,10,20,60)) for k,v in d.items()})
        f=validate(f.loc[f.index.get_level_values("date").year>=2019])
        a=pool.submit(redundancy.analyze,legacy)
        b=pool.submit(patterns.analyze,pd.concat([legacy,f],axis=1),t[10])
        c=pool.submit(predictive.analyze,f,t)
        q=pool.submit(quantiles,f,t)
        ar=a.result()
        controls=pd.concat([baseline_controls,legacy[ar["representatives"]]],axis=1)
        controls=controls.loc[:,~controls.columns.duplicated()]
        ds={k:pool.submit(incremental.analyze,f[k],t[10],controls) for k in [f"K{i:02d}_20" for i in range(1,7)]}
        cr=c.result()
        return {"A":ar,"B":b.result(),"C":cr,"holm":predictive.holm_primary(cr),"deciles_daily":q.result(),"D":{k:v.result() for k,v in ds.items()}}
