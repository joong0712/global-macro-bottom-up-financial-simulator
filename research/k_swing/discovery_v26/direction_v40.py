"""V40 fixed directional discrimination and conditional diagnostics."""
import numpy as np
from scipy.stats import rankdata
from .candidate_study import rank_ic

def fit_classes(x,y,e):
    from sklearn.linear_model import LogisticRegression
    ok=e&np.isfinite(x).all(-1)&np.isfinite(y)
    n=ok.sum(1);ok[n<100]=False
    days=int((n>=100).sum())
    if days<100:raise ValueError("Insufficient training days")
    a=x[ok];b=y[ok].astype(int)
    w=np.broadcast_to(1/np.maximum(n,1)[:,None],ok.shape)[ok].copy();w*=len(w)/w.sum()
    if set(np.unique(b))!={0,1,2}:raise ValueError("Missing class")
    mu=np.average(a,axis=0,weights=w);sd=np.sqrt(np.average((a-mu)**2,axis=0,weights=w));sd[sd<1e-12]=1
    z=((a-mu)/sd).astype(np.float32)
    m=LogisticRegression(C=.1,max_iter=400,tol=1e-5,solver="lbfgs").fit(z,b,sample_weight=w)
    if np.any(m.n_iter_>=400) or not np.array_equal(m.classes_,[0,1,2]):raise ValueError("Classifier convergence or class order")
    return dict(model=m,mu=mu,sd=sd,base=np.bincount(b,weights=w,minlength=3)/w.sum(),days=days,rows=len(b))

def predict_classes(m,x,e):
    out=np.full((*e.shape,3),np.nan)
    for i,(a,b) in enumerate(zip(x,e)):
        ok=b&np.isfinite(a).all(-1)
        if ok.any():out[i,ok]=m["model"].predict_proba((a[ok]-m["mu"])/m["sd"])
    return out

def direction_scores(p):
    d,_,u=np.moveaxis(p,-1,0)
    return {"U":u,"D":np.log((u+.05)/(d+.05)),"E":u-d}

def metrics_event(s,y,g,n,e,min_names=100,p=None,constant=None):
    rows=[];paired=0
    for i,(a,b,c,d,m) in enumerate(zip(s,y,g,n,e)):
        ok=m&np.isfinite(a)&np.isfinite(b)&np.isfinite(c)&np.isfinite(d)
        if ok.sum()<min_names:continue
        a,b,c,d=a[ok],b[ok],c[ok],d[ok];paired+=len(a)
        if np.unique(a).size<2:continue
        top=rankdata(a)/len(a)>.9
        if not top.any():continue
        binary=b==2
        ic=rank_ic(a,binary.astype(float)) if np.unique(binary).size>1 else np.nan
        bs=bc=np.nan
        if p is not None:
            actual=np.eye(3)[b.astype(int)]
            bs=((p[i,ok]-actual)**2).sum(1).mean()
            bc=((constant-actual)**2).sum(1).mean()
        rows.append([ic,binary.mean(),binary[top].mean(),(b[top]==0).mean(),(b[top]==1).mean(),c[top].mean(),d[top].mean(),bs,bc])
    keys=("event_ic","base_up","top_up","top_down","top_neutral","top_gross","top_net","brier","constant_brier")
    if not rows:return dict(days=0,paired_rows=paired)
    z=np.asarray(rows);r={k:float(np.mean(z[np.isfinite(z[:,j]),j])) if np.isfinite(z[:,j]).any() else None for j,k in enumerate(keys)}
    r.update(days=len(rows),paired_rows=paired,lift=r["top_up"]/r["base_up"] if r["base_up"]>0 else None)
    return r

def trend_partial(x,y,v,q,e):
    ok=e&np.isfinite(x).all(-1)&np.isfinite(y)&np.isfinite(v)&np.isfinite(q)
    a=x[ok];b=y[ok]
    if len(b)<20 or np.unique(b).size<2:return np.full(x.shape[-1],np.nan)
    c=np.column_stack([np.ones(len(b)),v[ok],q[ok]])
    if np.linalg.matrix_rank(c)!=3:return np.full(x.shape[-1],np.nan)
    z=np.column_stack([a,b]);r=z-c@np.linalg.lstsq(c,z,rcond=None)[0]
    den=np.sqrt((r*r).sum(0));den[den<1e-10]=np.nan
    return (r[:,:-1].T@r[:,-1])/(den[:-1]*den[-1])

def trend_metrics(s,y,g,n,e,constant):
    rows=[];paired=0
    for a,b,c,d,m in zip(s,y,g,n,e):
        ok=m&np.isfinite(a)&np.isfinite(b)&np.isfinite(c)&np.isfinite(d)
        if ok.sum()<20:continue
        a,b,c,d=a[ok],b[ok],c[ok],d[ok];paired+=len(a)
        if np.unique(a).size<2:continue
        top=rankdata(a)/len(a)>.9
        if not top.any():continue
        ic=float(np.corrcoef(rankdata(a),rankdata(b))[0,1]) if np.unique(b).size>1 else np.nan
        rows.append([ic,b.mean(),b[top].mean(),c[top].mean(),d[top].mean(),((a-b)**2).mean(),((constant-b)**2).mean()])
    keys=("event_ic","base_rate","top_event_rate","top_gross","top_net","brier","constant_brier")
    if not rows:return dict(days=0,paired_rows=paired)
    z=np.asarray(rows);r={k:float(np.mean(z[np.isfinite(z[:,j]),j])) if np.isfinite(z[:,j]).any() else None for j,k in enumerate(keys)}
    r.update(days=len(rows),paired_rows=paired,ic_days=int(np.isfinite(z[:,0]).sum()),lift=r["top_event_rate"]/r["base_rate"] if r["base_rate"]>0 else None,sufficient=int(np.isfinite(z[:,0]).sum())>=100)
    return r
