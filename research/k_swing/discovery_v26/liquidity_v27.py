"""Literature-inspired exploratory signals; daily OHLCV is not signed order flow."""
import numpy as np
import pandas as pd

def ratio(a,b):
    return a.div(b.where(b.gt(0))).replace([np.inf,-np.inf],np.nan)

def compute(open_,close,amount,eligible):
    for f in (close,amount,eligible):
        if not f.index.equals(open_.index) or not f.columns.equals(open_.columns):
            raise ValueError("Unaligned panels")
    d=open_.index
    if not isinstance(d,pd.DatetimeIndex) or d.hasnans or not d.is_unique or not d.is_monotonic_increasing or not len(d) or d.min()<pd.Timestamp("2017-01-01") or d.max()>pd.Timestamp("2024-12-31"):
        raise ValueError("Outside registered development sessions")
    q=amount.where(amount.gt(0))
    r=np.log(ratio(close.where(close.gt(0)),open_)).where(q.notna())
    good=r.notna()&q.notna()
    q=q.where(good)
    def total(x):return x.rolling(20,min_periods=20).sum()
    pos=r.gt(0);neg=r.lt(0)
    up=total(q.where(pos,0).where(good))
    down=total(q.where(neg,0).where(good))
    l1=(ratio(total(r.clip(lower=0)),up)-ratio(total((-r).clip(lower=0)),down))*q.rolling(20,min_periods=20).mean()
    impact=ratio(r.abs(),q)
    count_up=total(pos.astype(float).where(good))
    count_down=total(neg.astype(float).where(good))
    a=ratio(total(impact.where(pos,0).where(good)),count_up).where(count_up.ge(5))
    b=ratio(total(impact.where(neg,0).where(good)),count_down).where(count_down.ge(5))
    l2=ratio(a-b,a+b)
    recent=impact.rolling(20,min_periods=20).mean()
    l3=np.log(ratio(recent.shift(20),recent).where(lambda x:x.gt(0)))
    rank=l3.where(eligible).rank(axis=1,pct=True)
    l4=l1*rank
    return {k:v.where(eligible).replace([np.inf,-np.inf],np.nan) for k,v in {"L01":l1,"L02":l2,"L03":l3,"L04":l4}.items()}
