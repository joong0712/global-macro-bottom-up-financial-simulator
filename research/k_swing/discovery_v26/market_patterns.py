"""Track B descriptive comparisons; no trading or inference from censored outcomes."""
import numpy as np
import pandas as pd

def checked_years(d):
    """Validate the actual date values, not a potentially shared index cache."""
    if not isinstance(d,pd.DatetimeIndex):
        raise ValueError("Only sorted 2019-2022 sessions: index is not DatetimeIndex")
    ticks=d.asi8.copy()
    years=np.asarray(d.year).copy()
    checks={"unique":len(np.unique(ticks))==len(ticks),"sorted":bool(np.all(ticks[1:]>ticks[:-1])),"nonmissing":not bool(np.any(ticks==pd.NaT.value)),"nonempty":bool(len(ticks)),"within_window":bool(np.all((years>=2019)&(years<=2022)))}
    if not all(checks.values()):
        raise ValueError(f"Only sorted 2019-2022 sessions: checks={checks}, n={len(d)}")
    years.setflags(write=False)
    return years

def prepare_labels(open_,close,eligible):
    years=checked_years(close.index)
    for frame in (open_,eligible):
        if not frame.index.equals(close.index) or not frame.columns.equals(close.columns):
            raise ValueError("Unaligned panels")
    if not close.columns.is_unique:
        raise ValueError("Duplicate ticker columns")
    if eligible.isna().to_numpy().any():
        raise ValueError("Missing eligibility")
    op=open_.to_numpy(dtype=float,copy=True)
    cl=close.to_numpy(dtype=float,copy=True)
    e=eligible.to_numpy(dtype=bool,copy=True)
    for a in (op,cl,e):
        a.setflags(write=False)
    return op,cl,e,years

def array_labels(op,cl,e,years,h):
    if h not in (1,3,5,10,20):raise ValueError("Unsupported horizon")
    if op.shape!=cl.shape or e.shape!=cl.shape or len(years)!=len(cl):
        raise ValueError("Unaligned arrays")
    y=np.full(cl.shape,np.nan,dtype=float)
    if h>=len(cl):return y
    entry=op[1:len(cl)-h+1]; exit_=cl[h:]
    same=((years[:-h]-2019)//2)==((years[h:]-2019)//2)
    valid=e[:-h]&same[:,None]&np.isfinite(entry)&np.isfinite(exit_)&(entry>0)&(exit_>0)
    with np.errstate(over="ignore",invalid="ignore"):
        np.divide(exit_,entry,out=y[:-h],where=valid)
        y[:-h]-=1
    y[~np.isfinite(y)]=np.nan
    return y

def forward_labels(open_,close,eligible,h):
    return pd.DataFrame(array_labels(*prepare_labels(open_,close,eligible),h),index=close.index,columns=close.columns)

def summarize(cube,names,labels,eligible,dates,h):
    if cube.shape!=(len(dates),eligible.shape[1],len(names)) or labels.shape!=eligible.shape:
        raise ValueError("Unaligned arrays")
    y=np.asarray(labels); e=np.asarray(eligible,dtype=bool)
    rows=[]
    years=np.asarray(dates.year if isinstance(dates,pd.DatetimeIndex) else dates)
    for a,b in [(2019,2020),(2021,2022)]:
        block=(years>=a)&(years<=b)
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
