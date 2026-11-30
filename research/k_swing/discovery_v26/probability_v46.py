"""Forecast events from signal close; never simulate trades."""
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
from .winner_v39 import p_two

THRESHOLDS=(.03,.05,.10,.15,.20,.30)
HORIZONS=(1,3,5,10,20)

def paths(cl,op,hi,lo,eligible,years,h):
    if h not in HORIZONS or np.any((years<2019)|(years>2024)):raise ValueError("Invalid research horizon/calendar")
    if any(a.shape!=cl.shape for a in (op,hi,lo,eligible)) or len(years)!=len(cl):raise ValueError("Shape mismatch")
    result={k:np.full(cl.shape,np.nan,dtype=np.float32) for k in ("close","high","low","trend")}
    n=len(cl)-h
    if n<=0:return result
    c=cl[:n];ok=eligible[:n]&np.isfinite(c)&(c>0)&(((years[:n]-2019)//2)==((years[h:]-2019)//2))[:,None]
    mx=np.full(c.shape,-np.inf);mn=np.full(c.shape,np.inf)
    total=np.zeros_like(c);ab=total.copy();pos=total.copy();prev=c
    with np.errstate(divide="ignore",invalid="ignore"):
        for j in range(1,h+1):
            a,b,d,z=(x[j:n+j] for x in (op,hi,lo,cl))
            ok&=np.isfinite(a)&np.isfinite(b)&np.isfinite(d)&np.isfinite(z)&(a>0)&(d>0)&(b>=np.maximum(a,z))&(d<=np.minimum(a,z))
            mx=np.maximum(mx,b);mn=np.minimum(mn,d)
            step=np.log(z/prev);total+=step;ab+=np.abs(step);pos+=step>0;prev=z
        close=cl[h:]/c-1
        for k,v in (("close",close),("high",mx/c-1),("low",mn/c-1)):
            result[k][:n]=np.where(ok,v,np.nan)
        if h==20:result["trend"][:n]=np.where(ok,(close>=.05)&(total/ab>=.4)&(pos>=12),np.nan)
    return result

def labels(p,kind,threshold):
    if kind=="trend":
        a=p["trend"];b=p["close"]
        return a,np.where(np.isfinite(b),(b<=-.05).astype(float),np.nan)
    a=p["close"] if kind=="close" else p["high"]
    b=p["close"] if kind=="close" else p["low"]
    return np.where(np.isfinite(a),(a>=threshold).astype(float),np.nan),np.where(np.isfinite(b),(b<=-threshold).astype(float),np.nan)

def selected_indices(score,e,fraction):
    ix=np.flatnonzero(e&np.isfinite(score))
    if len(ix)<2 or np.ptp(score[ix])<=1e-12:return np.array([],dtype=int)
    k=max(1,int(np.ceil(len(ix)*fraction)))
    return ix[np.argsort(-score[ix],kind="stable")[:k]]

def describe(score,y,down,e,min_names=100,fractions=(.01,.05,.10),prob=False,constant=None,auc=True):
    daily={f:np.full((len(y),5),np.nan) for f in fractions}
    counts={f:np.zeros(4,dtype=int) for f in fractions}
    quality=[];observed=events=downs=0
    base=[]
    for i,(s,t,d,m) in enumerate(zip(score,y,down,e)):
        valid=m&np.isfinite(t)&np.isfinite(d)
        n=int(valid.sum());observed+=n;events+=int((valid&(t==1)).sum());downs+=int((valid&(d==1)).sum())
        if n:base.append(t[valid].mean())
        if m.sum()<min_names or not n:continue
        b=t[valid].mean();nd=d[valid].mean()
        pair=valid&np.isfinite(s)
        if auc and pair.sum()>=min_names and np.unique(t[pair]).size==2:
            a=s[pair];z=t[pair];n1=int(z.sum());n0=len(z)-n1
            roc=(rankdata(a)[z==1].sum()-n1*(n1+1)/2)/(n1*n0)
            ap=average_precision_score(z,a)
            bs=np.mean((a-z)**2) if prob else np.nan
            cb=np.mean((constant-z)**2) if prob else np.nan
            quality.append([roc,ap,bs,cb])
        for f in fractions:
            ix=selected_indices(s,m,f);k=len(ix)
            if not k:continue
            obs=ix[np.isfinite(t[ix])&np.isfinite(d[ix])];nobs=len(obs)
            wins=int((t[obs]==1).sum());loss=int((d[obs]==1).sum())
            counts[f]+=[k,nobs,wins,loss]
            if nobs:
                daily[f][i]=[wins/nobs,b,loss/nobs,nd,wins/int(t[valid].sum()) if t[valid].sum()>0 else np.nan]
    out=dict(signal_rows=int(e.sum()),observable=observed,events=events,down_events=downs,
        base_rate=float(np.mean(base)) if base else None,quality_days=len(quality),top={})
    if quality:
        z=np.asarray(quality)
        for j,k in enumerate(("auc","average_precision","brier","constant_brier")):
            out[k]=float(np.nanmean(z[:,j])) if np.isfinite(z[:,j]).any() else None
    for f,z in daily.items():
        good=np.isfinite(z[:,0]);c=counts[f]
        a=np.nanmean(z[good],axis=0) if good.any() else np.full(5,np.nan)
        delta=z[:,0]-z[:,1]
        out["top"][str(f)]=dict(days=int(good.sum()),selected=int(c[0]),observed=int(c[1]),events=int(c[2]),down_events=int(c[3]),coverage=float(c[1]/c[0]) if c[0] else None,
          precision=float(a[0]),base=float(a[1]),lift=float(a[0]/a[1]) if a[1]>0 else None,delta=float(a[0]-a[1]),down=float(a[2]),base_down=float(a[3]),
          recall=float(a[4]),p=p_two(delta) if auc else None)
    return out

def contrast(x,y,e):
    rows=[]
    for a,b,m in zip(x,y,e):
        ok=m&np.isfinite(b)&np.isfinite(a).all(-1)
        w=ok&(b==1);l=ok&(b==0)
        if min(w.sum(),l.sum())>=5:rows.append(a[w].mean(0)-a[l].mean(0))
    return dict(days=len(rows),mean=np.mean(rows,axis=0).tolist() if rows else [None]*x.shape[-1])

def failure(summary):
    z=summary["top"]["0.05"];flags=[]
    if not z["days"]:flags.append("CONSTANT_OR_NO_LABELS")
    if z["days"]<100 or z["observed"]<1000:flags.append("INSUFFICIENT_SAMPLE")
    if z["coverage"] is None or z["coverage"]<.9:flags.append("LOW_LABEL_COVERAGE")
    if z["lift"] is None or z["lift"]<1.25:flags.append("WEAK_LIFT")
    if not np.isfinite(z["delta"]) or z["delta"]<.005:flags.append("LOW_ABSOLUTE_GAIN")
    if np.isfinite(z["down"]) and z["down"]>z["base_down"]:flags.append("DOWNSIDE_COENRICHMENT")
    return flags

def gate_probability(summary,nodes,finite):
    if nodes>15:return "COMPLEXITY"
    if not finite:return "NONFINITE"
    for z in failure(summary):
        if z!="DOWNSIDE_COENRICHMENT":return z
    a=summary["top"]["0.05"]
    if a["p"] is None or a["p"]>.05/6:return "WEAK_BLOCK_EVIDENCE"
    return None
