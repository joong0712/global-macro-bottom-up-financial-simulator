"""Probability-only multiclass recalibration; preserves structural zeros."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from .probability_v46 import selected_indices
from .winner_v39 import p_two

def active_classes(both):
    return np.arange(4 if both else 3)

def fit_calibrator(p,z,e,both,variant,min_names):
    if variant not in ("temperature","offset"):raise ValueError("Unknown calibration variant")
    active=active_classes(both);ok=e&np.isfinite(z)&np.isfinite(p).all(-1)
    n=ok.sum(1);ok[n<min_names]=False
    days=int((n>=min_names).sum())
    y=z[ok].astype(int);counts=np.bincount(y,minlength=4)
    if days<100 or np.any(counts[active]<100) or np.any(counts[len(active):]):return None,dict(reason="INSUFFICIENT_CALIBRATION",days=days,counts=counts.tolist())
    a=np.log(np.clip(p[ok][:,active],1e-12,1))
    w=np.broadcast_to(1/np.maximum(n,1)[:,None],ok.shape)[ok].copy();w/=w.sum()
    k=len(active);offset=variant=="offset"
    def objective(theta):
        logits=theta[0]*a
        if offset:logits[:,1:]+=theta[1:]
        lp=logits-logsumexp(logits,axis=1,keepdims=True)
        reg=theta.copy();reg[0]-=1
        loss=-np.dot(w,lp[np.arange(len(y)),y])+.001*np.dot(reg,reg)
        delta=np.exp(lp);delta[np.arange(len(y)),y]-=1;delta*=w[:,None]
        grad=np.array([np.sum(delta*a),*delta[:,1:].sum(0)]) if offset else np.array([np.sum(delta*a)])
        return loss,grad+.002*reg
    init=np.zeros(k if offset else 1);init[0]=1
    opt=minimize(objective,init,jac=True,method="L-BFGS-B",bounds=[(.25,4)]+[(-4,4)]*(len(init)-1),options={"maxiter":200,"ftol":1e-10})
    if not opt.success or not np.isfinite(opt.x).all():return None,dict(reason="OPTIMIZATION_FAILED",days=days,status=str(opt.message))
    return opt.x,dict(days=days,counts=counts.tolist(),slope=float(opt.x[0]),bias=opt.x[1:].tolist(),objective=float(opt.fun))

def apply_calibrator(p,e,both,theta):
    active=active_classes(both);out=np.full_like(p,np.nan,dtype=float)
    if theta is None:return p.copy()
    for i,(a,m) in enumerate(zip(p,e)):
        ok=m&np.isfinite(a).all(-1)
        if not ok.any():continue
        logits=theta[0]*np.log(np.clip(a[ok][:,active],1e-12,1))
        if len(theta)>1:logits[:,1:]+=theta[1:]
        v=np.zeros((ok.sum(),4));v[:,active]=np.exp(logits-logsumexp(logits,axis=1,keepdims=True))
        out[i,ok]=v
    return out

def reference(z,e,min_names):
    rows=[]
    for a,m in zip(z,e):
        ok=m&np.isfinite(a)
        if ok.sum()>=min_names:rows.append(np.bincount(a[ok].astype(int),minlength=4)/ok.sum())
    return np.mean(rows,axis=0) if rows else None

def reliability(prob,event,e,min_names):
    counts=np.zeros(10,int);mass=np.zeros(10);pred=np.zeros(10);obs=np.zeros(10);days=0
    for p,y,m in zip(prob,event,e):
        ok=m&np.isfinite(p)&np.isfinite(y)
        if ok.sum()<min_names:continue
        a=p[ok];b=y[ok];ix=np.minimum((np.clip(a,0,1)*10).astype(int),9)
        counts+=np.bincount(ix,minlength=10)
        mass+=np.bincount(ix,minlength=10)/len(a)
        pred+=np.bincount(ix,weights=a,minlength=10)/len(a)
        obs+=np.bincount(ix,weights=b,minlength=10)/len(a);days+=1
    bins=[dict(lo=i/10,hi=(i+1)/10,count=int(counts[i]),weight=float(mass[i]/days) if days else None,
        predicted=float(pred[i]/mass[i]) if mass[i] else None,observed=float(obs[i]/mass[i]) if mass[i] else None) for i in range(10)]
    return dict(days=days,bins=bins,ece=float(np.abs(pred-obs).sum()/days) if days else None,gap=float((pred-obs).sum()/days) if days else None)

def block_ci(v):
    v=np.asarray(v,float);ok=np.isfinite(v)
    if ok.sum()<100:return None
    rng=np.random.default_rng(20261130);n=len(v);blocks=int(np.ceil(n/20));draws=[]
    for _ in range(10):
        start=rng.integers(0,n,size=(500,blocks,1))
        ix=((start+np.arange(20))%n).reshape(500,-1)[:,:n]
        a=v[ix];den=np.isfinite(a).sum(1)
        draws.extend((np.nansum(a,axis=1)/np.maximum(den,1))[den>0])
    return np.quantile(draws,[.025,.975]).tolist() if draws else None

def top_gap(prob,event,e,min_names):
    daily=np.full(len(event),np.nan);p=[];y=[];selected=observed=0
    for i,(a,b,m) in enumerate(zip(prob,event,e)):
        if m.sum()<min_names:continue
        ix=selected_indices(a,m,.05);selected+=len(ix)
        j=ix[np.isfinite(b[ix])];observed+=len(j)
        if len(j):
            p.append(float(a[j].mean()));y.append(float(b[j].mean()));daily[i]=p[-1]-y[-1]
    return dict(selected=selected,observed=observed,coverage=observed/selected if selected else None,days=len(p),
        predicted=float(np.mean(p)) if p else None,actual=float(np.mean(y)) if y else None,
        gap=float(np.nanmean(daily)) if p else None,ci95=block_ci(daily),p=p_two(daily))

def losses(p,z,e,min_names):
    out=np.full((len(z),6),np.nan)
    for i,(a,b,m) in enumerate(zip(p,z,e)):
        ok=m&np.isfinite(b)&np.isfinite(a).all(-1)
        if ok.sum()<min_names:continue
        a=a[ok];y=np.eye(4)[b[ok].astype(int)]
        up=a[:,1]+a[:,3];dn=a[:,2]+a[:,3];u=y[:,1]+y[:,3];d=y[:,2]+y[:,3]
        def logloss(q,t):
            q=np.clip(q,1e-12,1-1e-12)
            return -np.mean(t*np.log(q)+(1-t)*np.log1p(-q))
        out[i]=[np.mean(np.sum((a-y)**2,axis=1)),-np.mean(np.sum(y*np.log(np.clip(a,1e-12,1)),axis=1)),
                np.mean((up-u)**2),logloss(up,u),np.mean((dn-d)**2),logloss(dn,d)]
    return out

def loss_summary(a):
    return {k:float(np.nanmean(a[:,i])) if np.isfinite(a[:,i]).any() else None for i,k in enumerate(("joint_brier","joint_logloss","up_brier","up_logloss","down_brier","down_logloss"))}
