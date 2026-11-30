"""Daily signed path proxies, not intraday realized semivariance."""
import numpy as np
import pandas as pd

def signed_features(ret,shock,q,cl,hi,lo,resid):
    def ratio(a,b):return a/b.where(b>0)
    def balance(r):
        return ratio((r*r.abs()).rolling(20,min_periods=20).sum(),r.pow(2).rolling(20,min_periods=20).sum())
    s=shock.clip(lower=0)
    loc=(cl-lo)/(hi-lo).where(hi>lo)-.5
    out={"D01":balance(ret),
         "D02":ratio((ret*s).rolling(5,min_periods=5).sum(),(ret.abs()*s).rolling(5,min_periods=5).sum()),
         "D03":ratio((np.sign(ret)*q).rolling(5,min_periods=5).sum(),q.rolling(5,min_periods=5).sum()),
         "D04":ret.rolling(5,min_periods=5).mean()-ret.shift(5).rolling(15,min_periods=15).mean(),
         "D05":loc.rolling(5,min_periods=5).mean()-loc.shift(5).rolling(15,min_periods=15).mean(),
         "D06":balance(resid)}
    return {k:v.replace([np.inf,-np.inf],np.nan) for k,v in out.items()}

def fit_binary(x,y,e,min_names):
    from sklearn.linear_model import LogisticRegression
    ok=e&np.isfinite(x).all(-1)&np.isfinite(y)
    n=ok.sum(1);ok[n<min_names]=False
    days=int((n>=min_names).sum())
    if days<100:raise ValueError("Insufficient binary training days")
    a=x[ok];b=y[ok].astype(int)
    if set(np.unique(b))!={0,1}:raise ValueError("Missing binary class")
    w=np.broadcast_to(1/np.maximum(n,1)[:,None],ok.shape)[ok].copy();w*=len(w)/w.sum()
    mu=np.average(a,axis=0,weights=w);sd=np.sqrt(np.average((a-mu)**2,axis=0,weights=w));sd[sd<1e-12]=1
    m=LogisticRegression(C=.1,max_iter=400,tol=1e-5,solver="lbfgs").fit(((a-mu)/sd).astype(np.float32),b,sample_weight=w)
    if np.any(m.n_iter_>=400) or not np.array_equal(m.classes_,[0,1]):raise ValueError("Binary convergence or class order")
    return dict(model=m,mu=mu,sd=sd,base=float(np.average(b,weights=w)),days=days,rows=len(b))

def predict_binary(m,x,e):
    out=np.full(e.shape,np.nan)
    for i,(a,b) in enumerate(zip(x,e)):
        ok=b&np.isfinite(a).all(1)
        if ok.any():out[i,ok]=m["model"].predict_proba((a[ok]-m["mu"])/m["sd"])[:,1]
    return out

def fit_two(x,classes,e):
    extreme=np.where(np.isfinite(classes),(classes!=1).astype(float),np.nan)
    direction=np.where(extreme==1,(classes==2).astype(float),np.nan)
    return fit_binary(x,extreme,e,100),fit_binary(x,direction,e,20)

def predict_two(models,x,e):
    extreme=predict_binary(models[0],x,e);up=predict_binary(models[1],x,e)
    p=np.stack([extreme*(1-up),1-extreme,extreme*up],axis=-1)
    return {"D":2*up-1,"E":extreme*(2*up-1),"U":extreme*up},p,up

def conditional_brier(prob,classes,e,constant):
    rows=[]
    for a,b,m in zip(prob,classes,e):
        ok=m&np.isfinite(a)&np.isfinite(b)&(b!=1)
        if ok.sum()<20:continue
        y=b[ok]==2;rows.append([np.mean((a[ok]-y)**2),np.mean((constant-y)**2)])
    if not rows:return dict(days=0)
    a=np.mean(rows,axis=0)
    return dict(days=len(rows),brier=float(a[0]),constant_brier=float(a[1]))

def partial_lag(x,y,v,q,e,surge):
    ok=e&np.isfinite(x)&np.isfinite(y)&np.isfinite(v)&np.isfinite(q)
    z=x[ok];b=y[ok]
    if len(b)<20 or min((b==1).sum(),(b==0).sum())<(5 if surge else 1):return np.nan
    c=np.column_stack([np.ones(len(b)),v[ok],q[ok]])
    if np.linalg.matrix_rank(c)!=3:return np.nan
    a=np.column_stack([z,b]);r=a-c@np.linalg.lstsq(c,a,rcond=None)[0]
    den=np.linalg.norm(r[:,0])*np.linalg.norm(r[:,1])
    return float(r[:,0]@r[:,1]/den) if den>1e-10 else np.nan
