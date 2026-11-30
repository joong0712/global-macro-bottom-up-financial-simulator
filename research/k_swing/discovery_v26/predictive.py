import numpy as np
import pandas as pd
from .common import validate,daily_ic,blocks

def pvalue(s):
    x=s.to_numpy(dtype=float)
    if len(x)<40 or np.isfinite(x).sum()<40:return 1.
    rng=np.random.default_rng(20261130)
    centered=x-np.nanmean(x)
    starts=rng.integers(0,len(x),size=(5000,int(np.ceil(len(x)/20))))
    idx=(starts[:,:,None]+np.arange(20))%len(x)
    samples=centered[idx.reshape(5000,-1)[:,:len(x)]]
    counts=np.isfinite(samples).sum(axis=1)
    means=np.divide(np.nansum(samples,axis=1),counts,out=np.full(5000,np.nan),where=counts>0)
    # Undefined draws count against rejection, never as evidence for it.
    return (1+np.sum((means>=np.nanmean(x)) | ~np.isfinite(means)))/5001

def analyze(features,targets):
    f=validate(features); t=validate(targets)
    rows=[]
    for col in f:
        for h in t:
            ic=daily_ic(f[col],t[h])
            for period,s in zip(("2019-2020","2021-2022"),blocks(ic)):
                rows.append(dict(feature=col,horizon=h,period=period,ic=s.mean(),days=int(s.count()),p=pvalue(s)))
    return pd.DataFrame(rows)

def holm_primary(results):
    z=results[(results.horizon==10)&results.feature.isin([f"K{i:02d}_20" for i in range(1,7)])]
    p=z.groupby("feature").p.max().reindex([f"K{i:02d}_20" for i in range(1,7)]).fillna(1).sort_values()
    return pd.Series(np.minimum(1,np.maximum.accumulate(p.to_numpy()*np.arange(6,0,-1))),index=p.index)
