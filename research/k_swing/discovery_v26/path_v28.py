"""Fixed V28 hypotheses; not trading recommendations."""
import numpy as np
import pandas as pd

def div(a,b):
    return a.div(b.where(b.gt(0))).replace([np.inf,-np.inf],np.nan)

def roll(a,n,method="sum"):
    return getattr(a.rolling(n,min_periods=n),method)()

def residual(r,m):
    # Matched market observations per ticker, coefficients frozen at T-1.
    x=pd.DataFrame(np.broadcast_to(m.to_numpy()[:,None],r.shape),index=r.index,columns=r.columns).where(r.notna())
    y=r.where(x.notna())
    mx=roll(x,60,"mean");my=roll(y,60,"mean")
    var=roll(x*x,60,"mean")-mx*mx
    cov=roll(x*y,60,"mean")-mx*my
    beta=div(cov,var.where(var>1e-14))
    alpha=my-beta*mx
    return (y-alpha.shift(1)-beta.shift(1)*x).replace([np.inf,-np.inf],np.nan)

def compute(open_,close,amount,eligible,k02):
    d=close.index
    if not isinstance(d,pd.DatetimeIndex) or not len(d) or d.hasnans or not d.is_unique or not d.is_monotonic_increasing or d.min()<pd.Timestamp("2017-01-01") or d.max()>pd.Timestamp("2024-12-31"):
        raise ValueError("Outside development dates")
    for f in (open_,amount,eligible,k02):
        if not f.index.equals(d) or not f.columns.equals(close.columns):raise ValueError("Unaligned panels")
    if not close.columns.is_unique or eligible.isna().to_numpy().any():raise ValueError("Invalid eligibility or columns")
    valid=open_.gt(0)&close.gt(0)&amount.gt(0)&np.isfinite(open_)&np.isfinite(close)&np.isfinite(amount)
    c=close.where(valid);o=open_.where(valid);q=amount.where(valid)
    r=np.log(div(c,c.shift(1)));g=np.log(div(o,c.shift(1)));intraday=np.log(div(c,o))
    m=r.where(eligible).mean(axis=1)
    e=residual(r,m)
    ret20=roll(r,20)
    concentration=div(roll(r*r,20),roll(r.abs(),20)**2)
    shock=np.log(div(q,roll(q.shift(1),20,"median"))).clip(lower=0)
    p1=ret20*(1-concentration)
    p2=-roll(r*shock,5,"mean")
    correction=div((-np.sign(g)*intraday).clip(lower=0),g.abs()+intraday.abs())
    p3=-roll(g*correction,20,"mean")
    p4=-div(roll(e,5),np.sqrt(roll(e*e,5)))
    risk=div(roll(e.clip(upper=0)**2,20),roll(e*e,20))
    p5=k02.where(eligible).rank(axis=1,pct=True)*(1-risk.where(eligible).rank(axis=1,pct=True))
    impact=div(intraday,q)
    pos=impact.where(intraday>0).rolling(20,min_periods=5).median()
    neg=(-impact).where(intraday<0).rolling(20,min_periods=5).median()
    p6=(pos-neg)*roll(q,20,"median")
    p6=p6.where(roll(impact.notna().astype(float),20).eq(20))
    market_adjusted=r.sub(m,axis=0)
    components={"RET20":ret20,"CONCENTRATION":concentration,"REV5":-roll(r,5),
                "VOLUME_SHOCK5":roll(shock,5,"mean"),"GAP20":roll(g,20,"mean"),
                "INTRADAY20":roll(intraday,20,"mean"),"MARKET_REV5":-roll(market_adjusted,5),
                "NEG_DOWNSIDE_SHARE":-risk}
    out={"P01":p1,"P02":p2,"P03":p3,"P04":p4,"P05":p5,"P06":p6}
    return tuple({k:v.where(eligible).replace([np.inf,-np.inf],np.nan) for k,v in z.items()} for z in (out,components))
