"""Causal long-SMA masks and fixed-budget filter-first candidate selection."""
import numpy as np
from .probability_v46 import selected_indices

def filters(cl,eligible):
    ma={n:cl.rolling(n,min_periods=n).mean() for n in (20,60,125,250)}
    aligned=(cl>=ma[20])&(ma[20]>=ma[60])&(ma[60]>=ma[125])&(ma[125]>=ma[250])&(ma[250]>0)
    trend=aligned&(cl>=cl.shift(20))
    for n,lag in ((20,5),(60,5),(125,20),(250,20)):
        trend=trend&(ma[n]>=ma[n].shift(lag))
    spread=ma[20]/ma[250]-1
    out={"long_aligned":aligned,"long_trend":trend}
    for z in (3,5,10,15,20,30):
        out["long_compact"+str(z)]=trend&(spread<=z/100)
    out["long_compact15_price"]=out["long_compact15"]&(cl/ma[20]-1<=.05)
    return {k:(v&eligible).fillna(False) for k,v in out.items()}

def filter_first(high,corrected,e,mask):
    result=[]
    for p,q,m,z in zip(high,corrected,e,mask):
        budget=len(selected_indices(p,m,.01)) if m.sum()>=100 else 0
        pool=np.flatnonzero(m&z&np.isfinite(p)&np.isfinite(q))
        if not budget or not len(pool):
            result.append(np.array([],int));continue
        k=max(1,int(np.ceil(len(pool)*.2)))
        ix=pool[np.argsort(-p[pool],kind="stable")[:k]]
        result.append(ix[np.argsort(-q[ix],kind="stable")[:budget]])
    return result
