"""Conventional indicators with causal plotting alignment and bounded fusion."""
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from .probability_v46 import selected_indices
from .repair_v411 import fit_offset
from .direction_policy_v417 import daily_events

def technical_features(cl,hi,lo,volume):
    def mean(a,n):return a.rolling(n,min_periods=n).mean()
    def total(a,n):return a.rolling(n,min_periods=n).sum()
    def div(a,b):return a/b.where(b>0)
    def ema(a,n):return a.ewm(span=n,adjust=False,min_periods=n,ignore_na=False).mean()
    def wilder(a,n):return a.ewm(alpha=1/n,adjust=False,min_periods=n,ignore_na=False).mean()
    def mid(n):return (hi.rolling(n,min_periods=n).max()+lo.rolling(n,min_periods=n).min())/2
    def emit(group,items):
        for name,a in items:
            yield group,name,a.where(cl.notna()).replace([np.inf,-np.inf],np.nan)
    tenkan=mid(9);kijun=mid(26);a=((tenkan+kijun)/2).shift(26);b=mid(52).shift(26)
    yield from emit("ichimoku",[("cloud_distance",np.log(div(cl,np.maximum(a,b)))),("tenkan_kijun",np.log(div(tenkan,kijun))),("cloud_twist",np.log(div(a,b))),("lag26_return",np.log(div(cl,cl.shift(26))))])
    ma={n:mean(cl,n) for n in (5,20,60,120,200)}
    yield from emit("sma",[("close_sma20",np.log(div(cl,ma[20]))),("sma5_20",np.log(div(ma[5],ma[20]))),("sma20_60",np.log(div(ma[20],ma[60]))),("sma60_120",np.log(div(ma[60],ma[120]))),("close_sma200",np.log(div(cl,ma[200])))])
    macd=ema(cl,12)-ema(cl,26)
    yield from emit("macd",[("macd_line",div(macd,cl)),("macd_hist",div(macd-ema(macd,9),cl))])
    change=cl.diff()
    g=wilder(change.clip(lower=0),14);l=wilder(-change.clip(upper=0),14)
    rsi=100*div(g,g+l);rsi=rsi.mask((g==0)&(l==0),50)
    yield from emit("rsi",[("rsi14",rsi)])
    up=hi.diff();dn=-lo.diff();valid=up.notna()&dn.notna()&cl.shift(1).notna()
    plus=up.where((up>dn)&(up>0),0).where(valid);minus=dn.where((dn>up)&(dn>0),0).where(valid)
    tr=np.maximum(hi-lo,np.maximum((hi-cl.shift(1)).abs(),(lo-cl.shift(1)).abs())).where(valid)
    atr=wilder(tr,14);pdi=100*div(wilder(plus,14),atr);mdi=100*div(wilder(minus,14),atr)
    dx=100*div((pdi-mdi).abs(),pdi+mdi);dx=dx.mask((pdi==0)&(mdi==0),0)
    yield from emit("dmi",[("di_spread",pdi-mdi),("adx14",wilder(dx,14))])
    yield from emit("obv",[("obv_change20",div(total(np.sign(change)*volume,20),total(volume,20)))])
    loc=div(2*cl-hi-lo,hi-lo);loc=loc.mask((hi==lo)&(cl==hi)&(cl>0),0)
    yield from emit("cmf",[("cmf20",div(total(loc*volume,20),total(volume,20)))])
    sd=cl.rolling(20,min_periods=20).std(ddof=0)
    pos=div(cl-ma[20],2*sd);pos=pos.mask((sd==0)&cl.notna(),0)
    yield from emit("bollinger",[("bb_position",pos),("bb_width",div(4*sd,ma[20]))])

def funnel(p,e,fraction=.20):
    out=np.zeros(e.shape,bool)
    for i,(s,m) in enumerate(zip(p,e)):
        out[i,selected_indices(s,m,fraction)]=True
    return out

def corrected(p,x,e,top,beta):
    out=p.copy()
    out[top]=expit(logit(np.clip(p[top],1e-9,1-1e-9))+.5*np.clip(x[top]@beta[1:],-.5,.5))
    if not np.array_equal(np.isfinite(out),e):raise ValueError("Probability coverage")
    return out

def ranking(p,e,top):
    if np.any(top&~e):raise ValueError("Invalid funnel")
    out=np.full(p.shape,np.nan)
    out[e]=logit(np.clip(p[e],1e-9,1-1e-9))
    out[top]+=100
    return out

def fit_groups(p,x,y,d,e,groups,min_names,top):
    """Group choice on correction labels only, never outer results."""
    base,_=daily_events(p,y,d,e,min_names,.05)
    fits={};audit={};gains=[]
    def fit(key,keys):
        ids=sorted({i for k in keys for i in groups[k]})
        beta,info=fit_offset(p,y,top,x[...,ids],5)
        audit[key]={**info,"groups":list(keys),"ids":ids}
        if beta is None:return
        fits[key]=(ids,beta)
        q=corrected(p,x[...,ids],e,top,beta)
        arr,_=daily_events(ranking(q,e,top),y,d,e,min_names,.05)
        delta=arr[:,0]-base[:,0];ok=np.isfinite(delta)
        audit[key]["screen_days"]=int(ok.sum())
        audit[key]["screen_gain"]=float(delta[ok].mean()) if ok.any() else None
        if len(keys)==1 and ok.sum()>=100:gains.append((key,audit[key]["screen_gain"]))
    for k in sorted(groups):fit(k,[k])
    order=[k for k,v in sorted(gains,key=lambda kv:(-kv[1],kv[0]))]
    for n in (2,3):
        if len(order)>=n:fit("combo"+str(n),order[:n])
    fit("all",sorted(groups))
    return fits,audit,order
