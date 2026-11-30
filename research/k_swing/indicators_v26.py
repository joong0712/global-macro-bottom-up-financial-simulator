"""V26 exploratory indicators. Inputs are aligned daily wide frames; no future data."""
import numpy as np
import pandas as pd

def ratio(a, b):
    return a.div(b.where(b.ne(0))).replace([np.inf, -np.inf], np.nan)

def compute(close, amount, market, n=20, *, research_end="2022-12-31"):
    if n not in (5, 10, 20, 60):
        raise ValueError("Unregistered window")
    if not close.index.equals(amount.index) or not close.columns.equals(amount.columns) or not close.index.equals(market.index):
        raise ValueError("Unaligned inputs")
    if not close.index.is_monotonic_increasing or not close.index.is_unique:
        raise ValueError("Invalid session index")
    if research_end not in ("2022-12-31", "2024-12-31"):
        raise ValueError("Unregistered research end")
    if len(close) and close.index.max() > pd.Timestamp(research_end):
        raise ValueError("Forbidden evaluation dates")
    r = np.log(close.where(close.gt(0))).diff()
    q = amount.where(amount.gt(0))
    def total(x, w=n):
        return x.rolling(w, min_periods=w).sum()
    def eff(w):
        return ratio(total(r,w),total(r.abs(),w))
    pos = r.gt(0)
    neg = r.lt(0)
    valid = r.notna() & q.notna()
    qp = total(q.where(pos,0).where(valid))
    qn = total(q.where(neg,0).where(valid))
    k2 = (ratio(total(r.clip(lower=0).where(valid)),qp) -
          ratio(total((-r).clip(lower=0).where(valid)),qn))*q.rolling(n,min_periods=n).mean()
    down = market.lt(0)
    excess = r.sub(market,axis=0)
    mask = pd.DataFrame(np.broadcast_to(down.to_numpy()[:,None],r.shape),index=r.index,columns=r.columns)
    count = total(mask.astype(float))
    k3 = ratio(total(excess.where(mask,0).where(r.notna()).where(market.notna(),axis=0)),count).where(count.ge(5))
    def side_var(mask):
        return ratio(total(r.pow(2).where(mask,0).where(r.notna())),total(mask.astype(float)))
    vp, vn = side_var(pos), side_var(neg)
    k4 = np.log(ratio(ratio(vp,vp.shift(n)),ratio(vn,vn.shift(n))).where(lambda x:x.gt(0)))
    prev = r.shift(1)
    shock = prev.lt(0)
    valid_pair = r.notna() & prev.notna()
    k5 = ratio(total(r.where(shock,0).where(valid_pair)),total((-prev).where(shock,0).where(valid_pair))).where(total(shock.astype(float)).ge(5))
    return {"K01":eff(n),"K02":k2,"K03":k3,"K04":k4,"K05":k5,"K06":(eff(n)+eff(2*n)+eff(3*n))/3}
