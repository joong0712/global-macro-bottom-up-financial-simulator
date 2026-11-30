"""Signal-only cohorts, independent corrections, no execution/return objective."""
import numpy as np
from .probability_v46 import selected_indices
from .repair_v411 import fit_offset,apply_offset
from .evolution_v48 import fit_conditional
from .formula_v45 import predict_formula
from .winner_v39 import p_two

def add_changes(w,x,wn,xn):
    a=[w];names=list(wn)
    for key in ("W01","W08","range"):
        z=w[...,wn.index(key)] if key in wn else x[...,xn.index(key)]
        for lag in (5,20):
            d=np.full(z.shape,np.nan,dtype=np.float32);d[lag:]=z[lag:]-z[:-lag]
            a.append(d[...,None]);names.append(key+"_change"+str(lag))
    return np.concatenate(a,axis=-1),names

def split(p,e,min_names):
    hi=np.zeros(e.shape,bool);low=hi.copy()
    for i,(a,m) in enumerate(zip(p,e)):
        if m.sum()<min_names:continue
        ix=selected_indices(a,m,.05)
        if not len(ix):continue
        hi[i,ix]=True;low[i]=m&~hi[i]
    return hi,low

def contrasts(p,y,d,e,x,vol,turn):
    n,f=x.shape[0],x.shape[-1]
    effects=np.full((n,f),np.nan);diff=np.full_like(effects,np.nan);down_diff=np.full_like(effects,np.nan)
    for i,(s,u,b,m,a,v,t) in enumerate(zip(p,y,d,e,x,vol,turn)):
        ok=m&np.isfinite(u)&np.isfinite(b)&np.isfinite(s)&np.isfinite(a).all(-1)
        pos=ok&(u==1);neg=ok&(u==0)
        if min(pos.sum(),neg.sum())>=2:diff[i]=a[pos].mean(0)-a[neg].mean(0)
        fd=neg&(b==1);ft=neg&(b==0)
        if min(fd.sum(),ft.sum())>=2:down_diff[i]=a[fd].mean(0)-a[ft].mean(0)
        if ok.sum()<20 or not pos.any() or not neg.any():continue
        c=np.column_stack([np.ones(ok.sum()),s[ok],v[ok],t[ok]])
        if np.linalg.matrix_rank(c)!=4:continue
        target=np.column_stack([a[ok],u[ok]-s[ok]])
        rr=target-c@np.linalg.lstsq(c,target,rcond=None)[0]
        den=np.linalg.norm(rr[:,:f],axis=0)*np.linalg.norm(rr[:,-1])
        effects[i]=np.divide(rr[:,:f].T@rr[:,-1],den,out=np.full(f,np.nan),where=den>1e-12)
    def avg(z):return float(np.nanmean(z)) if np.isfinite(z).any() else None
    report=[]
    for j in range(f):
        z=effects[:,j];report.append(dict(effect=avg(z),days=int(np.isfinite(z).sum()),p=p_two(z),up_minus_nonup=avg(diff[:,j]),down_minus_neutral=avg(down_diff[:,j]),group_days=int(np.isfinite(diff[:,j]).sum())))
    return report

def linear_terms(report,names):
    items=[(j,q) for j,q in enumerate(report) if q["days"]>=100 and q["effect"] is not None and abs(q["effect"])>=.01]
    return [j for j,q in sorted(items,key=lambda a:(-abs(a[1]["effect"]),names[a[0]]))[:3]]

def fit_expert(p,y,x,e,names,report,variant,min_names):
    if variant=="symbolic":
        model,audit=fit_conditional(x,y-p,e,names)
        if model is None:return None,audit
        if audit["nodes"]>15:return None,{**audit,"reason":"COMPLEXITY"}
        raw=predict_formula(model,x,e)
        if not np.isfinite(raw[e]).all():return None,{**audit,"reason":"NONFINITE"}
        mu=float(raw[e].mean());sd=float(raw[e].std())
        if sd<=1e-12:return None,{**audit,"reason":"CONSTANT"}
        a=np.clip((raw-mu)/sd,-4,4)[...,None]
        beta,info=fit_offset(p,y,e,a,min_names)
        return (dict(model=model,mu=mu,sd=sd,beta=beta) if beta is not None else None),{**audit,**info,"mu":mu,"sd":sd}
    ids=[] if variant=="intercept" else linear_terms(report,names)
    if variant=="linear" and not ids:return None,dict(reason="NO_TERMS")
    beta,info=fit_offset(p,y,e,x[...,ids],min_names)
    return (dict(ids=ids,beta=beta) if beta is not None else None),{**info,"terms":[names[j] for j in ids]}

def predict_expert(model,p,x,e):
    if "model" in model:
        raw=predict_formula(model["model"],x,e)
        a=np.clip((raw-model["mu"])/model["sd"],-4,4)[...,None]
    else:a=x[...,model["ids"]]
    return apply_offset(p,a,e,model["beta"])

def combine(p,x,e,hi,low,models):
    out=p.copy()
    for name,mask in (("high",hi),("low",low)):
        if name in models:out[mask]=predict_expert(models[name],p,x,mask)[mask]
    if not np.array_equal(np.isfinite(out),e):raise ValueError("Specialist coverage mismatch")
    return out

def swaps(old,new,y,d,e,min_names):
    counts=dict(old_selected=0,new_selected=0,retained=0,added=0,removed=0,added_observed=0,removed_observed=0,recovered=0,lost_hits=0,new_down_only=0,removed_down_only=0)
    for a,b,u,v,m in zip(old,new,y,d,e):
        if m.sum()<min_names:continue
        oi=selected_indices(a,m,.05);ni=selected_indices(b,m,.05)
        add=np.setdiff1d(ni,oi);rem=np.setdiff1d(oi,ni)
        assert len(oi)==len(ni)
        counts["old_selected"]+=len(oi);counts["new_selected"]+=len(ni);counts["retained"]+=len(np.intersect1d(oi,ni))
        counts["added"]+=len(add);counts["removed"]+=len(rem)
        for ix,k,h,dd in ((add,"added_observed","recovered","new_down_only"),(rem,"removed_observed","lost_hits","removed_down_only")):
            ix=ix[np.isfinite(u[ix])&np.isfinite(v[ix])]
            counts[k]+=len(ix);counts[h]+=int((u[ix]==1).sum());counts[dd]+=int(((u[ix]==0)&(v[ix]==1)).sum())
    return counts
