"""Complementary formulas on frozen out-of-training base scores."""
import numpy as np
from scipy.special import expit,logit
from .winner_v39 import p_two
from .repair_v411 import fit_offset
from .evolution_v48 import fit_conditional
from .formula_v45 import predict_formula
from .specialists_v412 import split

def score_inputs(p,multi,subtype,direct,x,w,n,eligible,old_indices):
    def logit_(z):return logit(np.clip(z,1e-9,1-1e-9))
    a=np.concatenate([np.stack([logit_(s) for s in (p,multi,subtype,direct)],axis=-1),w,n,x[...,old_indices]],axis=-1)
    for i,m in enumerate(eligible):
        if m.any():a[i,m]-=a[i,m].mean(0)
    a[~eligible]=np.nan
    return a.astype(np.float32)

def _corr(a,b):
    a=a-a.mean(0);b=b-b.mean(0)
    den=np.linalg.norm(a,axis=0)*np.linalg.norm(b)
    return np.divide(a.T@b,den,out=np.full(a.shape[1],np.nan),where=den>1e-12)

def screen(a,p,y,vol,turn,e,names,min_names):
    f=a.shape[-1];n=len(a)
    partial=np.full((n,f),np.nan);unadjusted=partial.copy()
    corr=np.full((n,f,f),np.nan)
    for i,(x,s,t,v,q,m) in enumerate(zip(a,p,y,vol,turn,e)):
        ok=m&np.isfinite(x).all(-1)&np.isfinite(s)&np.isfinite(v)&np.isfinite(q)
        if ok.sum()<min_names:continue
        z=x[ok]-x[ok].mean(0);norm=np.linalg.norm(z,axis=0)
        den=norm[:,None]*norm[None,:]
        corr[i]=np.divide(z.T@z,den,out=np.full((f,f),np.nan),where=den>1e-12)
        ok&=np.isfinite(t)
        if ok.sum()<min_names or np.unique(t[ok]).size!=2:continue
        res=t[ok]-s[ok];z=x[ok]
        unadjusted[i]=_corr(z,res)
        c=np.column_stack([np.ones(ok.sum()),logit(np.clip(s[ok],1e-9,1-1e-9)),v[ok],q[ok]])
        if np.linalg.matrix_rank(c)<4:continue
        zz=np.column_stack([z,res]);rr=zz-c@np.linalg.lstsq(c,zz,rcond=None)[0]
        partial[i]=_corr(rr[:,:f],rr[:,-1])
    def mean(a,axis=0):
        ok=np.isfinite(a);cnt=ok.sum(axis)
        return np.divide(np.nansum(a,axis=axis),cnt,out=np.full(cnt.shape,np.nan),where=cnt>0)
    abs_corr=mean(np.abs(corr));signed=mean(corr);eff=mean(partial);un=mean(unadjusted)
    days=np.isfinite(partial).sum(0)
    records={name:dict(effect=float(eff[j]),unadjusted=float(un[j]),days=int(days[j]),p=p_two(partial[:,j])) for j,name in enumerate(names)}
    ids=[];rejected={}
    for j in sorted(range(f),key=lambda j:(-abs(eff[j]) if np.isfinite(eff[j]) else np.inf,names[j])):
        if j==0:rejected[names[j]]="BASELINE";continue
        if days[j]<100 or not np.isfinite(eff[j]) or abs(eff[j])<.01:rejected[names[j]]="WEAK_PARTIAL";continue
        check=abs_corr[j,[0]+ids]
        if not np.isfinite(check).all() or np.any(check>=.85):rejected[names[j]]="REDUNDANT_OR_UNDEFINED";continue
        if len(ids)>=6:rejected[names[j]]="TERM_LIMIT";continue
        ids.append(j)
    return ids,dict(features=records,signed_corr=signed.tolist(),absolute_corr=abs_corr.tolist(),names=list(names),selected=[names[j] for j in ids],rejected=rejected)

def design(a,ids,nonlinear=False):
    x=a[...,ids]
    if not nonlinear:return x
    prod=[(x[...,i]*x[...,j])[...,None] for i in range(len(ids)) for j in range(i+1,len(ids))]
    return np.concatenate([x]+prod,axis=-1)

def fit_composite(a,p,y,e,ids,names,variant,min_names):
    if not ids:return None,dict(reason="NO_SELECTED_TERMS")
    if variant=="symbolic":
        m,info=fit_conditional(a[...,ids],y-p,e,[names[j] for j in ids])
        if m is None:return None,info
        if info["nodes"]>15:return None,{**info,"reason":"COMPLEXITY"}
        raw=predict_formula(m,a[...,ids],e)
        if not np.isfinite(raw[e]).all():return None,{**info,"reason":"NONFINITE"}
        mu=float(raw[e].mean());sd=float(raw[e].std())
        if sd<=1e-12:return None,{**info,"reason":"CONSTANT"}
        w=np.clip((raw-mu)/sd,-4,4)[...,None]
        beta,fit=fit_offset(p,y,e,w,min_names)
        return (dict(ids=ids,model=m,mu=mu,sd=sd,beta=beta) if beta is not None else None),{**info,**fit,"mu":mu,"sd":sd}
    nonlinear=variant=="nonlinear"
    w=design(a,ids,nonlinear)
    terms=[names[j] for j in ids]
    if nonlinear:terms += [names[ids[i]]+"*"+names[ids[j]] for i in range(len(ids)) for j in range(i+1,len(ids))]
    beta,info=fit_offset(p,y,e,w,min_names)
    return (dict(ids=ids,nonlinear=nonlinear,beta=beta) if beta is not None else None),{**info,"terms":terms}

def apply_composite(model,a,p,e,min_names,high=False):
    if "model" in model:
        raw=predict_formula(model["model"],a[...,model["ids"]],e)
        w=np.clip((raw-model["mu"])/model["sd"],-4,4)[...,None]
    else:w=design(a,model["ids"],model["nonlinear"])
    mask=split(p,e,min_names)[0] if high else e
    out=p.copy()
    out[mask]=expit(logit(np.clip(p[mask],1e-9,1-1e-9))+.5*np.clip(w[mask]@model["beta"][1:],-.5,.5))
    return out
