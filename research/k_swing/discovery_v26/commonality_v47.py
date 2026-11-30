"""Signal-time controls; future labels used only in training and evaluation."""
import numpy as np
from scipy.stats import rankdata
from .probability_v46 import selected_indices
from .winner_v39 import p_two

def strata(vol,turn):
    return 3*np.digitize(vol,[-1/6,1/6])+np.digitize(turn,[-1/6,1/6])

def exclusive(y,d):
    ok=np.isfinite(y)&np.isfinite(d)&(y!=d)
    return np.where(ok,y,np.nan)

def controlled_day(x,y,e,vol,turn,min_names,min_class):
    ok=e&np.isfinite(y)&np.isfinite(x).all(-1)&np.isfinite(vol)&np.isfinite(turn)
    a=x[ok];b=y[ok];s=strata(vol[ok],turn[ok])
    raw=np.full(x.shape[-1],np.nan);eff=raw.copy()
    if min((b==0).sum(),(b==1).sum())>=min_class:
        raw=a[b==1].mean(0)-a[b==0].mean(0)
    aa=[];bb=[];wins=0
    for k in range(9):
        m=s==k;z=b[m]
        if m.sum()<5 or np.unique(z).size!=2:continue
        aa.append(a[m]-a[m].mean(0));bb.append(z-z.mean());wins+=int(z.sum())
    n=sum(len(z) for z in bb)
    if n>=min_names and min(wins,n-wins)>=min_class:
        u=np.concatenate(aa);v=np.concatenate(bb)
        den=np.sqrt((u*u).sum(0)*np.dot(v,v))
        eff=np.divide(u.T@v,den,out=eff,where=den>1e-12)
    return eff,raw,n

def contrast_series(x,y,e,vol,turn,min_names,min_class):
    effects=[];raw=[];counts=[]
    for a,b,m,v,q in zip(x,y,e,vol,turn):
        z,r,n=controlled_day(a,b,m,v,q,min_names,min_class)
        effects.append(z);raw.append(r);counts.append(n)
    return np.asarray(effects),np.asarray(raw),np.asarray(counts)

def select_terms(effects,names):
    items=[]
    for j,k in enumerate(names):
        v=effects[:,j];ok=np.isfinite(v)
        if k=="vol20" or ok.sum()<100:continue
        mean=float(v[ok].mean())
        if abs(mean)>=.02:items.append((k,1 if mean>0 else -1,mean,int(ok.sum())))
    return sorted(items,key=lambda z:(-abs(z[2]),z[0]))[:3]

def composite(x,e,names,terms):
    if not terms:raise ValueError("No training terms")
    s=np.mean([x[...,names.index(k)]*sign for k,sign,_,_ in terms],axis=0)
    direction=np.where(e,s,np.nan)
    mix=np.full(e.shape,np.nan)
    v=x[...,names.index("vol20")]
    for i,m in enumerate(e):
        ok=m&np.isfinite(s[i])&np.isfinite(v[i])
        if ok.any():mix[i,ok]=(rankdata(s[i,ok])+rankdata(v[i,ok]))/(2*ok.sum())
    return direction,mix

def matched_uplift(score,y,d,e,vol,turn,min_names):
    daily=np.full((len(y),3),np.nan);sel=obs=matched=wins=up_only=down_only=both=0
    for i,(s,t,b,m,v,q) in enumerate(zip(score,y,d,e,vol,turn)):
        if m.sum()<min_names:continue
        ix=selected_indices(s,m,.05);sel+=len(ix)
        valid=m&np.isfinite(t)&np.isfinite(b)&np.isfinite(v)&np.isfinite(q)
        ii=ix[valid[ix]];obs+=len(ii)
        if not len(ii):continue
        up_only+=int(((t[ii]==1)&(b[ii]==0)).sum())
        down_only+=int(((t[ii]==0)&(b[ii]==1)).sum())
        both+=int(((t[ii]==1)&(b[ii]==1)).sum())
        daily[i,2]=t[ii].mean()
        group=strata(v,q);n=0;actual=expected=0.
        for k in range(9):
            base=valid&(group==k);chosen=ii[group[ii]==k]
            if base.sum()<5 or not len(chosen):continue
            n+=len(chosen);actual+=t[chosen].sum();expected+=len(chosen)*t[base].mean()
        if n:
            daily[i,:2]=actual/n,expected/n;matched+=n;wins+=int(actual)
    delta=daily[:,0]-daily[:,1];ok=np.isfinite(delta)
    return dict(days=int(ok.sum()),selected=sel,observed=obs,matched=matched,matched_events=wins,
        coverage=matched/sel if sel else None,precision=float(daily[ok,0].mean()) if ok.any() else None,
        expected=float(daily[ok,1].mean()) if ok.any() else None,
        delta=float(delta[ok].mean()) if ok.any() else None,p=p_two(delta),
        exclusive_up=up_only/(up_only+down_only) if up_only+down_only else None,
        up_only=up_only,down_only=down_only,both=both),daily[:,2]

def paired_precision(a,b):
    delta=a-b;ok=np.isfinite(delta)
    return dict(days=int(ok.sum()),delta=float(delta[ok].mean()) if ok.any() else None,p=p_two(delta))
