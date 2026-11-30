"""Additional historical capital information; no fabricated investor/sector flow."""
import numpy as np
import pandas as pd
from .expanded_study import YEARS
from .repair_v411 import fit_offset,apply_offset
from scipy.special import expit,logit

def load_capital(root,sessions,codes):
    expected=[root/f"marcap-{y}.parquet" for y in YEARS]
    if sorted(root.glob("*.parquet"))!=expected:raise ValueError("Unexpected capital source files")
    parts=[];audit=[]
    for year,path in zip(YEARS,expected):
        raw=pd.read_parquet(path,columns=["Date","Code","Market","Close","Marcap","Stocks"])
        raw["Date"]=pd.to_datetime(raw.Date,errors="raise").dt.normalize()
        if raw.empty or not raw.Date.dt.year.eq(year).all():raise ValueError("Capital annual date mismatch")
        raw=raw.loc[raw.Market.isin(["KOSPI","KOSDAQ"])].copy()
        raw["Code"]=raw.Code.astype(str)
        if raw.duplicated(["Date","Code"]).any():raise ValueError("Duplicate capital row")
        for k in ("Close","Marcap","Stocks"):raw[k]=pd.to_numeric(raw[k],errors="coerce")
        a=raw[["Close","Marcap","Stocks"]].to_numpy(float)
        valid=np.isfinite(a).all(1)&(a>0).all(1)
        ratio=raw.Marcap/(raw.Close*raw.Stocks)
        consistent=valid&ratio.sub(1).abs().le(.01)
        audit.append(dict(year=year,rows=len(raw),positive_finite=int(valid.sum()),consistent=int(consistent.sum()),discrepant=int((valid&~consistent).sum())))
        raw["Marcap"]=raw.Marcap.where(consistent)
        parts.append(raw[["Date","Code","Marcap"]])
    raw=pd.concat(parts,ignore_index=True)
    return raw.pivot(index="Date",columns="Code",values="Marcap").reindex(index=sessions,columns=codes),audit

def capital_features(cap,q,ret,elig):
    cap=cap.shift(1).where(lambda a:a>0)
    q=q.where(q>0)
    def sum_(a,n):return a.rolling(n,min_periods=n).sum()
    def ratio(a,b):return a/b.where(b>0)
    m=q.where(elig).sum(axis=1,min_count=1)
    q5=sum_(q,5);q20=sum_(q.shift(5),20)
    c5=sum_(cap,5);c20=sum_(cap.shift(5),20)
    s5=q5.div(sum_(m,5),axis=0);s20=q20.div(sum_(m.shift(5),20),axis=0)
    r5=sum_(ret,5)
    ranks=cap.where(elig).rank(axis=1,pct=True)
    bucket=np.ceil(ranks*5).clip(lower=1,upper=5)
    peer=pd.DataFrame(np.nan,index=q.index,columns=q.columns)
    for k in range(1,6):
        z=r5.where(elig&(bucket==k))
        n=z.count(axis=1)
        avg=(z.rsub(z.sum(axis=1,min_count=1),axis=0)).div((n-1).where(n>=21),axis=0)
        peer=peer.mask(z.notna(),z-avg)
    out={"N01":np.log(ratio(q,cap)),"N02":np.log(ratio(q5,c5)),
         "N03":np.log(ratio(ratio(q5,c5),ratio(q20,c20))),
         "N04":np.log(cap),"N05":np.log(ratio(s5,s20)),"N06":peer}
    return {k:v.replace([np.inf,-np.inf],np.nan) for k,v in out.items()}

def availability(x,e):
    return np.isfinite(x[e]).mean(axis=0)

def prepare_optional(x,train,eligible):
    med=np.nanmedian(x[train][eligible[train]],axis=0)
    if not np.isfinite(med).all():raise ValueError("Missing training capital feature")
    missing=~np.isfinite(x)
    return np.concatenate([np.where(missing,med,x),missing.astype(np.float32)],axis=-1).astype(np.float32),med

def repair(p,y,e,x,min_names):
    return fit_offset(p,y,e,x,min_names)

def predict_repair(p,e,x,beta):
    out=np.full(p.shape,np.nan)
    delta=.5*np.clip(x[e]@beta[1:],-.5,.5)
    out[e]=expit(logit(np.clip(p[e],1e-9,1-1e-9))+delta)
    return out
