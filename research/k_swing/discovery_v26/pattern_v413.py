"""Frozen causal subtype assignment and bounded marginal probability mixtures."""
import numpy as np
from scipy.special import expit,logit
from .direction_path_v41 import fit_binary,predict_binary
from .repair_v411 import fit_offset,daily_brier
from .probability_v46 import selected_indices
from .specialists_v412 import split

def fit_medians(w,e):
    a=w[e]
    if not len(a):raise ValueError("No eligible optional features")
    med=np.nanmedian(a,axis=0)
    if not np.isfinite(med).all():raise ValueError("Missing training feature")
    return med

def features(x,w,med):
    missing=~np.isfinite(w)
    a=np.where(missing,med,w)
    return np.concatenate([x,a,missing.astype(np.float32)],axis=-1).astype(np.float32)

def fit_centroids(x,y,e,n_rank=23,k=4):
    from sklearn.cluster import KMeans
    rng=np.random.default_rng(20261130);rows=[]
    for a,b,m in zip(x,y,e):
        ix=np.flatnonzero(m&(b==1)&np.isfinite(a).all(-1))
        if len(ix)<5:continue
        j=rng.choice(ix,min(32,len(ix)),replace=False)
        rows.append(a[j,:n_rank])
    if len(rows)<100:raise ValueError("Insufficient subtype days")
    a=np.concatenate(rows)
    model=KMeans(n_clusters=k,n_init=10,random_state=20261130).fit(a)
    c=model.cluster_centers_
    if np.unique(c,axis=0).shape[0]!=k:raise ValueError("Degenerate subtype centers")
    order=np.lexsort(c[:,::-1].T);c=c[order]
    separation=np.linalg.norm(c[:,None]-c[None,:],axis=-1)
    return c,dict(days=len(rows),sample_rows=len(a),centroids=c.tolist(),separation=separation.tolist())

def assign(x,e,centers):
    out=np.full(e.shape,-1,dtype=np.int8)
    for i,(a,m) in enumerate(zip(x,e)):
        ok=m&np.isfinite(a).all(-1)
        if ok.any():out[i,ok]=np.argmin(np.sum((a[ok,None,:centers.shape[1]]-centers[None,:,:])**2,axis=-1),axis=1)
    if not np.array_equal(out>=0,e):raise ValueError("Subtype assignment coverage")
    return out

def fit_experts(x,y,e,groups,k):
    direct=fit_binary(x,y,e,100)
    experts={};fallback={}
    for g in range(k):
        try:experts[g]=fit_binary(x,y,e&(groups==g),20)
        except ValueError as exc:fallback[str(g)]=str(exc)
    return direct,experts,fallback

def predict_experts(direct,experts,x,e,groups):
    p=predict_binary(direct,x,e)
    for g,m in experts.items():
        ok=e&(groups==g)
        p[ok]=predict_binary(m,x,ok)[ok]
    return p

def blend(old,new,e,weight):
    out=np.full(e.shape,np.nan)
    a=logit(np.clip(old[e],1e-9,1-1e-9));b=logit(np.clip(new[e],1e-9,1-1e-9))
    out[e]=expit(a+weight*np.clip(b-a,-.5,.5))
    return out

def daily_precision(p,y,d,e,min_names,fraction):
    out=np.full(len(y),np.nan)
    for i,(a,b,c,m) in enumerate(zip(p,y,d,e)):
        if m.sum()<min_names:continue
        ix=selected_indices(a,m,fraction)
        ix=ix[np.isfinite(b[ix])&np.isfinite(c[ix])]
        if len(ix):out[i]=b[ix].mean()
    return out

def select_weight(old,new,y,d,e,min_names):
    base=daily_precision(old,y,d,e,min_names,.05);bl=daily_brier(old,y,e,min_names)
    rows=[];chosen=0.;best=0.
    for w in (0.,.1,.25,.5):
        p=blend(old,new,e,w)
        diff=daily_precision(p,y,d,e,min_names,.05)-base
        bd=daily_brier(p,y,e,min_names)-bl
        n=int(np.isfinite(diff).sum());nb=int(np.isfinite(bd).sum())
        gain=float(np.nanmean(diff)) if n else None;loss=float(np.nanmean(bd)) if nb else None
        rows.append(dict(weight=w,days=n,brier_days=nb,precision_delta=gain,brier_delta=loss))
        if n>=100 and nb>=100 and gain>=.005 and loss<=.0002 and gain>best:chosen=w;best=gain
    return chosen,rows

def fit_high(p,y,w,e,min_names):
    hi,_=split(p,e,min_names)
    return fit_offset(p,y,hi,w,5)

def apply_high(p,w,e,hi,beta):
    out=p.copy()
    if beta is None:return out
    out[hi]=expit(logit(np.clip(p[hi],1e-9,1-1e-9))+.5*np.clip(w[hi]@beta[1:],-.25,.25))
    return out

def subtype_counts(groups,y,d,e,old,min_names,k):
    hi,_=split(old,e,min_names)
    out=[]
    for g in range(k):
        m=e&(groups==g);ok=m&np.isfinite(y)&np.isfinite(d)
        up=ok&(y==1);dn=ok&(d==1)
        out.append(dict(group=g,signal=int(m.sum()),observed=int(ok.sum()),up=int(up.sum()),down=int(dn.sum()),both=int((up&dn).sum()),missed=int((up&~hi).sum()),selected=int((m&hi).sum()),up_rate=float(up.sum()/ok.sum()) if ok.any() else None))
    return out
