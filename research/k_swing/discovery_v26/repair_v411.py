"""Probability residual repair; fit only to frozen out-of-training predictions."""
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize
from .probability_v46 import selected_indices

def weak_features(ret,op,cl,hi,lo,q,market,shock):
    def mean(a,n):return a.rolling(n,min_periods=n).mean()
    def sum_(a,n):return a.rolling(n,min_periods=n).sum()
    def ratio(a,b):return a/b.where(b>0)
    def downside(a,n):return ratio(sum_(a.clip(upper=0)**2,n),sum_(a**2,n))
    loc=ratio(cl-lo,hi-lo)-.5
    # Flat bars are neutral only when valid positive OHLC prices.
    loc=loc.mask((hi==lo)&(cl==hi)&(cl>0),0)
    rel=ret.sub(market,axis=0)
    md=market<0
    neg=rel.where(md,0,axis=0).where(rel.notna())
    count=md.astype(float).rolling(20,min_periods=20).sum()
    resist=sum_(neg,20).div(count.where(count>=5),axis=0)
    gap=np.log(op/cl.shift(1));intraday=np.log(cl/op);g=gap-intraday
    floor=cl.rolling(20,min_periods=20).min();ceil=cl.rolling(20,min_periods=20).max()
    out={"W01":downside(ret,5)-downside(ret.shift(5),20),
         "W02":ratio(sum_(loc*q,5),sum_(q,5)),
         "W03":ratio(resist,ret.rolling(20,min_periods=20).std(ddof=0)),
         "W04":ratio(mean(g,5)-mean(g.shift(5),20),ret.shift(5).rolling(20,min_periods=20).std(ddof=0)),
         "W05":ratio(cl-floor,ceil-floor),
         "W06":mean(shock,2)-mean(shock.shift(2),3),
         "W07":downside(rel,5),"W08":mean(np.sign(ret)*loc,5)}
    return {k:v.replace([np.inf,-np.inf],np.nan) for k,v in out.items()}

def diagnose(p,y,d,e,w,x,vol,turn,min_names):
    n,f=w.shape[0],w.shape[-1]
    residual=np.full((n,f),np.nan);groups=np.full((n,3,f),np.nan)
    redundancy=np.full((n,f,x.shape[-1]+f),np.nan)
    daily=np.full((n,4),np.nan);counts=np.zeros(7,dtype=np.int64)
    for i,(s,t,b,m,a,c,v,q) in enumerate(zip(p,y,d,e,w,x,vol,turn)):
        if m.sum()<min_names:continue
        ix=selected_indices(s,m,.05);chosen=np.zeros(m.shape,bool);chosen[ix]=True
        ok=m&np.isfinite(s)&np.isfinite(t)&np.isfinite(b)&np.isfinite(a).all(-1)&np.isfinite(c).all(-1)
        tp=ok&chosen&(t==1);fp=ok&chosen&(t==0);fn=ok&~chosen&(t==1);tn=ok&~chosen&(t==0)
        fd=fp&(b==1);ft=fp&(b==0)
        z=np.array([tp.sum(),fp.sum(),fn.sum(),tn.sum(),fd.sum(),ft.sum(),(tp&(b==1)).sum()])
        counts+=z
        if z[0]+z[1]:daily[i,0]=z[0]/(z[0]+z[1]);daily[i,2]=s[tp|fp].mean()-daily[i,0]
        if z[0]+z[2]:daily[i,1]=z[0]/(z[0]+z[2])
        daily[i,3]=z[:2].sum()
        for j,(aa,bb) in enumerate(((tp,fp),(fn,tn),(fd,ft))):
            if min(aa.sum(),bb.sum())>=2:groups[i,j]=a[aa].mean(0)-a[bb].mean(0)
        if ok.sum()<min_names:continue
        controls=np.column_stack([np.ones(ok.sum()),s[ok],v[ok],q[ok]])
        target=np.column_stack([a[ok],t[ok]-s[ok]])
        if np.linalg.matrix_rank(controls)==4:
            rr=target-controls@np.linalg.lstsq(controls,target,rcond=None)[0]
            den=np.linalg.norm(rr[:,:f],axis=0)*np.linalg.norm(rr[:,-1])
            residual[i]=np.divide(rr[:,:f].T@rr[:,-1],den,out=np.full(f,np.nan),where=den>1e-12)
        # redundancy uses known signal-time values only, not label observability
        known=m&np.isfinite(a).all(-1)&np.isfinite(c).all(-1)
        if known.sum()>=min_names:
            aa=a[known]-a[known].mean(0);bb=np.column_stack([c[known],a[known]]);bb-=bb.mean(0)
            den=np.linalg.norm(aa,axis=0)[:,None]*np.linalg.norm(bb,axis=0)[None,:]
            redundancy[i]=np.divide(aa.T@bb,den,out=np.full(den.shape,np.nan),where=den>1e-12)
    return residual,groups,redundancy,daily,dict(zip(("tp","fp","fn","tn","fp_down","fp_neutral","tp_both"),map(int,counts)))

def choose(effects,correlations,names,n_old):
    with np.errstate(invalid="ignore"):
        corr=np.nanmean(correlations,axis=0)
    candidates=[]
    for j,k in enumerate(names):
        ok=np.isfinite(effects[:,j]);old=np.abs(corr[j,:n_old])
        if ok.sum()<100 or not np.isfinite(old).all():continue
        value=float(effects[ok,j].mean())
        if abs(value)>=.01 and old.max()<.85:candidates.append((j,k,value,int(ok.sum()),float(old.max())))
    selected=[]
    for j,k,v,n,r in sorted(candidates,key=lambda a:(-abs(a[2]),a[1])):
        if all(np.isfinite(corr[j,n_old+i]) and abs(corr[j,n_old+i])<.85 for i,*_ in selected):
            selected.append((j,k,v,n,r))
        if len(selected)==3:break
    return selected,corr

def fit_offset(p,y,e,w,min_names):
    ok=e&np.isfinite(p)&np.isfinite(y)&np.isfinite(w).all(-1)
    n=ok.sum(1);ok[n<min_names]=False
    z=y[ok];days=int((n>=min_names).sum())
    if days<100 or np.unique(z).size!=2:return None,dict(reason="INSUFFICIENT_CORRECTION",days=days)
    a=np.column_stack([np.ones(len(z)),w[ok]]);offset=logit(np.clip(p[ok],1e-9,1-1e-9))
    wt=np.broadcast_to(1/np.maximum(n,1)[:,None],ok.shape)[ok].copy();wt/=wt.sum()
    def obj(beta):
        t=offset+a@beta;loss=np.dot(wt,np.logaddexp(0,t)-z*t)+.01*np.dot(beta[1:],beta[1:])
        grad=a.T@(wt*(expit(t)-z));grad[1:]+=.02*beta[1:]
        return loss,grad
    opt=minimize(obj,np.zeros(a.shape[1]),jac=True,method="L-BFGS-B",bounds=[(-4,4)]*a.shape[1],options={"maxiter":200,"ftol":1e-12})
    if not opt.success or not np.isfinite(opt.x).all():return None,dict(reason="OPTIMIZATION_FAILED",message=str(opt.message))
    return opt.x,dict(days=days,rows=len(z),objective=float(opt.fun),intercept=float(opt.x[0]),weights=opt.x[1:].tolist())

def apply_offset(p,w,e,beta):
    out=np.full(p.shape,np.nan);ok=e&np.isfinite(p)&np.isfinite(w).all(-1)
    out[ok]=expit(logit(np.clip(p[ok],1e-9,1-1e-9))+beta[0]+w[ok]@beta[1:])
    return out

def daily_brier(p,y,e,min_names):
    out=np.full(len(y),np.nan)
    for i,(a,b,m) in enumerate(zip(p,y,e)):
        ok=m&np.isfinite(a)&np.isfinite(b)
        if ok.sum()>=min_names:out[i]=np.mean((a[ok]-b[ok])**2)
    return out
