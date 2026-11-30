"""Track B descriptive comparisons; no trading or inference from censored outcomes."""
import numpy as np
import pandas as pd

def forward_labels(open_,close,eligible,h):
    if h not in (1,3,5,10,20):raise ValueError("Unsupported horizon")
    if not (open_.index.equals(close.index) and open_.columns.equals(close.columns) and eligible.index.equals(close.index) and eligible.columns.equals(close.columns)):
        raise ValueError("Unaligned panels")
    d=close.index
    if not isinstance(d,pd.DatetimeIndex):
        raise ValueError("Only sorted 2019-2022 sessions: index is not DatetimeIndex")
    checks={"unique":bool(d.is_unique),"sorted":bool(d.is_monotonic_increasing),"nonmissing":not bool(d.hasnans),"nonempty":bool(len(d)),"within_window":bool(np.asarray((d.year>=2019)&(d.year<=2022)).all())}
    if not all(checks.values()):
        raise ValueError(f"Only sorted 2019-2022 sessions: checks={checks}, n={len(d)}")
    block=pd.Series((d.year-2019)//2,index=d)
    same=block.eq(block.shift(-h))
    entry=open_.shift(-1); exit_=close.shift(-h)
    y=(exit_.where(exit_.gt(0))/entry.where(entry.gt(0))-1).replace([np.inf,-np.inf],np.nan)
    return y.where(eligible).where(same,axis=0)

def summarize(cube,names,labels,eligible,dates,h):
    if cube.shape!=(len(dates),eligible.shape[1],len(names)) or labels.shape!=eligible.shape:
        raise ValueError("Unaligned arrays")
    y=np.asarray(labels); e=np.asarray(eligible,dtype=bool)
    rows=[]
    for a,b in [(2019,2020),(2021,2022)]:
        block=(dates.year>=a)&(dates.year<=b)
        yp=y[block]; ep=e[block]
        valid=np.isfinite(yp)
        masks={"up":ep&valid&(yp>=.05),"down":ep&valid&(yp<=-.05),"middle":ep&valid&(yp>-.05)&(yp<.05),"missing":ep&~valid}
        for group,mask in masks.items():
            n=int(mask.sum())
            for j,name in enumerate(names):
                x=np.asarray(cube[block,:,j])[mask]
                x=x[np.isfinite(x)]
                rows.append({"period":f"{a}-{b}","horizon":h,"group":group,"feature":name,"eligible_rows":int(ep.sum()),"group_rows":n,"valid_feature_rows":len(x),"mean":float(x.mean()) if len(x) else np.nan,"median":float(np.median(x)) if len(x) else np.nan})
    return pd.DataFrame(rows)
