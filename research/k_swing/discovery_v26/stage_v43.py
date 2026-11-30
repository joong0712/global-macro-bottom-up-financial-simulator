"""Causal trailing stage proxies; no future event timestamps."""
import numpy as np

def stage_features(ret,cl,hi,lo,q):
    def mean(a,n):return a.rolling(n,min_periods=n).mean()
    def std(a,n):return a.rolling(n,min_periods=n).std(ddof=0)
    def med(a,n):return a.rolling(n,min_periods=n).median()
    def ratio(a,b):return a/b.where(b>0)
    def eff(n):
        return ratio(ret.rolling(n,min_periods=n).sum(),ret.abs().rolling(n,min_periods=n).sum())
    logq=np.log(q.where(q>0))
    rng=np.log(hi.where(hi>0)/lo.where(lo>0))
    zq=ratio(mean(logq,5)-mean(logq.shift(5),20),std(logq.shift(5),20))
    br=np.log(ratio(cl,hi.shift(1).rolling(20,min_periods=20).max()))
    out={"L01":np.log(ratio(std(ret,20),std(ret,60))),
         "L02":np.log(ratio(mean(rng,5),mean(rng,20))),
         "L03":np.log(ratio(med(q,20),med(q,60))),
         "L04":ratio(mean(ret,5)-mean(ret.shift(5),20),std(ret.shift(5),20)),
         "L05":zq,"L06":mean(np.sign(ret),20),
         "L07":br,"L08":np.log(ratio(cl,hi.shift(1).rolling(60,min_periods=60).max())),
         "L09":br*zq.clip(lower=0),
         "L10":eff(60),"L11":np.log(ratio(cl,cl.rolling(60,min_periods=60).max())),
         "L12":eff(20)-eff(60)}
    return {k:v.replace([np.inf,-np.inf],np.nan) for k,v in out.items()}
