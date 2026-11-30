"""Market context, frozen regime weights and bounded date-level calibration."""
import numpy as np
from scipy.special import expit,logit
from .pattern_v413 import blend,daily_precision,select_weight
from .repair_v411 import daily_brier,fit_offset

def fit_context(raw,train):
    a=raw[train]
    mu=np.nanmedian(a,axis=0);sd=np.nanstd(a,axis=0)
    if not np.isfinite(mu).all() or not np.isfinite(sd).all():raise ValueError("Missing training market context")
    sd=np.where(sd>1e-12,sd,1.)
    return mu,sd,float(mu[1])

def context(raw,mu,sd,cut):
    missing=~np.isfinite(raw)
    z=np.where(missing,0.,np.clip((raw-mu)/sd,-4,4))
    regime=np.where(missing[:,:2].any(1),-1,2*(raw[:,0]>0).astype(int)+(raw[:,1]>cut).astype(int))
    return np.column_stack([z,missing.astype(float)]).astype(np.float32),regime

def context_features(x,c,vol_index,w05_index):
    cc=np.broadcast_to(c[:,None,:],(*x.shape[:2],6))
    z=cc[...,:3]
    return np.concatenate([x,cc,z*x[...,vol_index,None],z*x[...,w05_index,None]],axis=-1).astype(np.float32)

def select_regime_weights(old,new,y,d,e,regime,min_names):
    glob,grid=select_weight(old,new,y,d,e,min_names)
    base=daily_precision(old,y,d,e,min_names,.05);bl=daily_brier(old,y,e,min_names)
    weights={};audit={}
    for g in range(4):
        m=regime==g;best=0.;chosen=glob;rows=[]
        for w in (0.,.1,.25,.5):
            p=blend(old[m],new[m],e[m],w)
            q=daily_precision(p,y[m],d[m],e[m],min_names,.05)-base[m]
            b=daily_brier(p,y[m],e[m],min_names)-bl[m]
            n=int(np.isfinite(q).sum());nb=int(np.isfinite(b).sum())
            gain=float(np.nanmean(q)) if n else None;loss=float(np.nanmean(b)) if nb else None
            rows.append(dict(weight=w,days=n,brier_days=nb,precision_delta=gain,brier_delta=loss))
            if n>=40 and nb>=40 and gain>=.005 and loss<=.0002 and gain>best:chosen=w;best=gain
        # If no local candidate passes, global is only a predeclared fallback.
        weights[g]=chosen;audit[str(g)]=dict(weight=chosen,fallback=best==0.,grid=rows)
    return glob,weights,dict(global_grid=grid,regimes=audit)

def apply_regime(old,new,e,regime,glob,weights):
    out=np.full(old.shape,np.nan)
    for g in (-1,0,1,2,3):
        m=regime==g
        out[m]=blend(old[m],new[m],e[m],weights.get(g,glob))
    return out

def fit_market_offset(p,y,e,c,min_names,constant=False):
    z=c[:,:0] if constant else c
    w=np.broadcast_to(z[:,None,:],(*e.shape,z.shape[1]))
    return fit_offset(p,y,e,w,min_names)

def apply_market_offset(p,e,c,beta):
    a=np.full(p.shape,np.nan)
    z=c[:,:0] if len(beta)==1 else c
    shift=.5*np.clip(beta[0]+z@beta[1:],-.5,.5)
    off=np.broadcast_to(shift[:,None],e.shape)
    a[e]=expit(logit(np.clip(p[e],1e-9,1-1e-9))+off[e])
    return a

def regime_report(p,y,d,e,regime,min_names):
    pr=daily_precision(p,y,d,e,min_names,.05);b=daily_brier(p,y,e,min_names)
    out={}
    for g in (-1,0,1,2,3):
        m=regime==g;ok=e[m]&np.isfinite(y[m])&np.isfinite(d[m])
        n=int(ok.sum())
        out[str(g)]=dict(calendar_days=int(m.sum()),signal=int(e[m].sum()),observed=n,event_rate=float(y[m][ok].mean()) if n else None,
          precision_days=int(np.isfinite(pr[m]).sum()),precision=float(np.nanmean(pr[m])) if np.isfinite(pr[m]).any() else None,
          brier_days=int(np.isfinite(b[m]).sum()),brier=float(np.nanmean(b[m])) if np.isfinite(b[m]).any() else None)
    return out
