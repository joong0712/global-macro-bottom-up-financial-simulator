"""Sparse probability surrogate with frozen teacher, no correction outcome access."""
import numpy as np
from scipy.special import expit,logit
from .winner_v39 import p_two

def distill(x,p,teacher,e,names,min_names=20,budgets=(3,6,9)):
    ok=e&np.isfinite(x).all(-1)&np.isfinite(p)&np.isfinite(teacher)
    n=ok.sum(1);ok[n<min_names]=False
    days=int((n>=min_names).sum())
    if days<100:raise ValueError("Insufficient distillation dates")
    a=x[ok].astype(float)
    y=np.clip(logit(np.clip(teacher[ok],1e-9,1-1e-9))-logit(np.clip(p[ok],1e-9,1-1e-9)),-.5,.5)
    w=np.broadcast_to(1/np.maximum(n,1)[:,None],ok.shape)[ok].copy();w/=w.sum()
    mu=np.average(a,axis=0,weights=w);sd=np.sqrt(np.average((a-mu)**2,axis=0,weights=w))
    valid=sd>1e-8;sd[~valid]=1
    a=(a-mu)/sd;ym=float(np.dot(w,y));z=y-ym;ids=[];res=z.copy();out={}
    for step in range(1,max(budgets)+1):
        choices=[j for j in range(len(names)) if valid[j] and j not in ids]
        if not choices:break
        score=np.abs(a.T@(w*res))
        j=min(choices,key=lambda j:(-score[j],names[j]));ids.append(j)
        aa=a[:,ids]
        beta=np.linalg.solve(aa.T@(w[:,None]*aa)+.01*np.eye(len(ids)),aa.T@(w*z))
        res=z-aa@beta
        if step in budgets:
            out[step]=dict(ids=ids.copy(),terms=[names[j] for j in ids],weights=beta.tolist(),mu=mu[ids].tolist(),sd=sd[ids].tolist(),intercept=ym,days=days,rows=len(y),teacher_mse=float(np.dot(w,res**2)))
    return out

def predict_distill(model,x,p,e):
    out=p.copy();a=x[e][:,model["ids"]]
    z=(a-np.asarray(model["mu"]))/np.asarray(model["sd"])
    d=model["intercept"]+z@np.asarray(model["weights"])
    out[e]=expit(logit(np.clip(p[e],1e-9,1-1e-9))+.25*np.clip(d,-.5,.5))
    if not np.array_equal(np.isfinite(out),e):raise ValueError("Distillation coverage")
    return out

def noninferiority(delta,margin):
    """Delta oriented so positive is better; conservative two-sided shifted-null test."""
    delta=np.asarray(delta,float);ok=np.isfinite(delta);n=int(ok.sum())
    mean=float(delta[ok].mean()) if n else None
    shifted=delta+margin
    p=p_two(shifted) if n>=100 and mean+margin>0 else 1.
    return dict(days=n,delta=mean,margin=margin,p=p)
