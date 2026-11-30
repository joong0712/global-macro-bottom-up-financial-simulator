"""Signal-time uptrend filters; no future price or labels enter selection."""
import numpy as np
from .probability_v46 import selected_indices
from .grid_v422 import block_interval

def filters(cl,eligible):
    ma={n:cl.rolling(n,min_periods=n).mean() for n in (5,20,60,120)}
    trend=(cl>=ma[20])&(ma[20]>=ma[20].shift(5))&(ma[60]>=ma[60].shift(5))&(cl>=cl.shift(20))
    aligned=trend&(ma[5]>=ma[20])&(ma[20]>=ma[60])&(ma[60]>0)
    spread=ma[5]/ma[60]-1
    dist=cl/ma[20]-1
    out={"trend_only":trend,"aligned":aligned}
    for z in (3,5,8):out["compact"+str(z)]=aligned&(spread<=z/100)
    out["compact5_price"]=out["compact5"]&(dist>=0)&(dist<=.05)
    out["compact5_long"]=out["compact5_price"]&(ma[60]>=ma[120])&(ma[120]>=ma[120].shift(10))
    vol=np.log(cl.where(cl>0)).diff().rolling(20,min_periods=20).std(ddof=0)
    out["compact5_lowvol"]=out["compact5_price"]&vol.le(vol.where(eligible).median(axis=1),axis=0)
    return {k:(v&eligible).fillna(False) for k,v in out.items()}

def select(s,e,top,mask,policy):
    result=[]
    for a,m,f,z in zip(s,e,top,mask):
        ix=selected_indices(a,m,.01) if m.sum()>=100 else np.array([],int)
        if policy=="veto":result.append(ix[z[ix]])
        elif policy=="refill":
            pool=np.flatnonzero(m&f&z&np.isfinite(a))
            result.append(pool[np.argsort(-a[pool],kind="stable")[:len(ix)]])
        else:raise ValueError("Unknown policy")
    return result

def audit(picks,y,d):
    rows=np.full((len(y),6),np.nan)
    n=obs=0;counts=np.zeros(6,int)
    for i,ix in enumerate(picks):
        n+=len(ix);u=y[i,ix];v=d[i,ix];ok=np.isfinite(u)&np.isfinite(v);u=u[ok];v=v[ok];obs+=len(u)
        if not len(u):continue
        events=np.column_stack([u,v,u*(1-v),(1-u)*v,u*v,(1-u)*(1-v)])
        counts+=events.sum(0).astype(int);rows[i]=events.mean(0)
    days=np.isfinite(rows[:,0])
    return dict(selected=n,observed=obs,missing=n-obs,signal_days=sum(bool(len(ix)) for ix in picks),observed_days=int(days.sum()),rates=rows[days].mean(0).tolist() if days.any() else [None]*6,counts=counts.tolist()),rows

def comparison(rows,base):
    z=rows-base;ok=np.isfinite(z).all(1)
    return dict(paired_days=int(ok.sum()),delta=z[ok].mean(0).tolist() if ok.any() else [None]*6,up_ci=block_interval(z[:,0]),down_ci=block_interval(z[:,1]),down_only_ci=block_interval(z[:,3]))
