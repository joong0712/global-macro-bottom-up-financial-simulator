"""V36 causal feature discovery and cross-fitted residual learning."""
import numpy as np
import pandas as pd

def conditional_difference(value,condition,valid,negative=None):
    a=value.where(valid)
    pos=condition.where(valid)
    n=pos.eq(True).rolling(20,min_periods=20).sum()
    neg=pos.eq(False) if negative is None else negative.where(valid).eq(True)
    m=neg.rolling(20,min_periods=20).sum()
    x=a.where(pos.eq(True),0).rolling(20,min_periods=20).sum()
    y=a.where(neg,0).rolling(20,min_periods=20).sum()
    full=valid.rolling(20,min_periods=20).sum().eq(20)
    return (x/n.where(n>=5)-y/m.where(m>=5)).where(full)

def features(op,hi,lo,cl,q,ret,gap,intraday,shock,resid):
    def efficiency(x):
        return x.rolling(20,min_periods=20).mean()/x.abs().rolling(20,min_periods=20).mean().where(lambda v:v>0)
    loc=(cl-lo)/(hi-lo).where(lambda v:v>0)-.5
    full=loc.notna()&shock.notna()
    valid=intraday.notna()&gap.notna()
    vol=resid.rolling(20,min_periods=20).std(ddof=0)*np.sqrt(5)
    d={
        "F01":efficiency(intraday),"F02":efficiency(gap),
        "F03":conditional_difference(loc,shock.gt(0),full),
        "F04":ret.rolling(20,min_periods=20).corr(shock),
        "F05":resid.rolling(5,min_periods=5).sum()/vol.where(vol>0),
        "F06":conditional_difference(intraday,gap.gt(0),valid,negative=gap.lt(0)),
        "F07":np.log(q.rolling(5,min_periods=5).median()/q.rolling(20,min_periods=20).median()),
        "F08":(np.log(cl/lo)-np.log(hi/cl)).rolling(20,min_periods=20).mean(),
    }
    return {k:v.replace([np.inf,-np.inf],np.nan) for k,v in d.items()}

def fit(x,y,e):
    if x.ndim!=3 or x.shape[:2]!=y.shape or y.shape!=e.shape:raise ValueError("Shape mismatch")
    n=x.shape[-1]
    xx=np.zeros((n+1,n+1));xy=np.zeros(n+1);days=rows=0
    for a,b,c in zip(x,y,e):
        mask=c&np.isfinite(a).all(1)&np.isfinite(b)
        k=int(mask.sum())
        if k<100:continue
        z=np.column_stack((np.ones(k),a[mask]))
        xx+=z.T@z/k;xy+=z.T@b[mask]/k
        days+=1;rows+=k
    if days<100:raise ValueError("Insufficient training days")
    xx/=days;xy/=days
    mu=xx[0,1:];cov=xx[1:,1:]-np.outer(mu,mu)
    sd=np.sqrt(np.maximum(np.diag(cov),0));sd[sd<1e-12]=1
    coef=np.linalg.solve(cov/np.outer(sd,sd)+.01*np.eye(n),(xy[1:]-mu*xy[0])/sd)
    return dict(mu=mu,sd=sd,coef=coef,intercept=xy[0],days=days,rows=rows)

def predict(model,x,e):
    return np.where(e,((x-model["mu"])/model["sd"])@model["coef"]+model["intercept"],np.nan)

def prior_mask(years,year,h=10):
    idx=np.flatnonzero(years<year)
    out=np.zeros(len(years),dtype=bool)
    if len(idx)>h:out[idx[:-h]]=True
    return out

def crossfit(x,y,e,years,end):
    if x.shape[-1]!=24 or years.min()<2019 or years.max()>2024 or end not in (2020,2022):
        raise ValueError("Unregistered fold")
    train=prior_mask(years,end+1)
    oof=np.full(y.shape,np.nan)
    audit=[]
    for yr in range(2020,end+1):
        tm=prior_mask(years,yr)
        vm=(years==yr)&train
        m=fit(x[tm,:,:16],y[tm],e[tm])
        oof[vm]=predict(m,x[vm,:,:16],e[vm])
        audit.append(dict(year=yr,fit_days=m["days"],fit_rows=m["rows"],last_train_index=int(np.flatnonzero(tm)[-1]),first_prediction_index=int(np.flatnonzero(vm)[0])))
    res=np.where(train[:,None],y-oof,np.nan)
    b=fit(x[train,:,:16],y[train],e[train])
    r1=fit(x[train,:,:16],res[train],e[train])
    r2=fit(x[train],res[train],e[train])
    direct=fit(x[train],y[train],e[train])
    return dict(base=b,r1=r1,r2=r2,direct=direct,audit=audit)

def scores(models,x,e):
    b=predict(models["base"],x[:,:,:16],e)
    return {"B00":b,"R01":b+predict(models["r1"],x[:,:,:16],e),
            "R02":b+predict(models["r2"],x,e),"R03":predict(models["direct"],x,e)}

def partial_rank(z,y,controls):
    from scipy.stats import rankdata
    a=rankdata(np.column_stack((z,y,controls)),axis=0)
    c=np.column_stack((np.ones(len(z)),a[:,2:]))
    if np.linalg.matrix_rank(c)!=c.shape[1]:return np.nan
    r=a[:,:2]-c@np.linalg.lstsq(c,a[:,:2],rcond=None)[0]
    if np.any(np.std(r,axis=0)<1e-10):return np.nan
    return float(np.corrcoef(r.T)[0,1])
