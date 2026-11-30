"""Signal-close path decomposition; no future observations in features."""
import numpy as np
from scipy.special import logit
from .winner_v39 import p_two
from .direction_policy_v417 import exclusive_target
from .direction_path_v41 import fit_binary,predict_binary
from .joint_v49 import audit

def path_features(ret,op,cl,hi,lo,q):
    def mean(a,n):return a.rolling(n,min_periods=n).mean()
    def total(a,n):return a.rolling(n,min_periods=n).sum()
    def div(a,b):return a/b.where(b>0)
    rng=np.log(hi/lo);shock=np.log(q/q.shift(1).rolling(20,min_periods=20).median())
    loc=div(cl-lo,hi-lo)-.5
    loc=loc.mask((hi==lo)&(cl==hi)&(cl>0),0)
    gap=np.log(op/cl.shift(1))-np.log(cl/op)
    signed=np.sign(ret)*q
    for lag,n in ((0,1),(1,2),(3,2),(5,5),(10,10)):
        prefix=f"T{lag:02d}_{n:02d}_"
        for k,a in (("ret",total(ret,n)),("range",mean(rng,n)),("shock",mean(shock,n)),
                    ("signed_amount",div(total(signed,n),total(q,n))),("location",mean(loc,n)),("gap_intra",mean(gap,n))):
            yield prefix+k,a.shift(lag).replace([np.inf,-np.inf],np.nan)
    def balance(a,n):return div(total(a*a.abs(),n),total(a*a,n))
    for k,a in (("range_expand",np.log(div(mean(rng,3),mean(rng.shift(3),17)))),
                ("shock_expand",mean(shock,3)-mean(shock.shift(3),17)),
                ("lead_lag",ret.rolling(10,min_periods=10).corr(shock.shift(1))-ret.shift(1).rolling(10,min_periods=10).corr(shock)),
                ("signed_balance_change",balance(ret,3)-balance(ret.shift(3),17))):
        yield k,a.replace([np.inf,-np.inf],np.nan)

def _mean(a):
    n=np.isfinite(a).sum(0)
    return np.divide(np.nansum(a,axis=0),n,out=np.full(n.shape,np.nan),where=n>0)

def diagnose(x,p,y,d,e,vol,turn,names):
    n,f=x.shape[0],x.shape[-1]
    groups=np.full((n,4,f),np.nan);partial=np.full((n,f),np.nan);raw=partial.copy()
    corr=np.full((n,f,f),np.nan)
    target=exclusive_target(y,d)
    for i,(a,s,u,v,m,vr,tr,t) in enumerate(zip(x,p,y,d,e,vol,turn,target)):
        known=m&np.isfinite(a).all(-1)&np.isfinite(s)&np.isfinite(vr)&np.isfinite(tr)
        if known.sum()>=20:
            z=a[known]-a[known].mean(0);norm=np.linalg.norm(z,axis=0);den=norm[:,None]*norm[None,:]
            corr[i]=np.divide(z.T@z,den,out=np.full((f,f),np.nan),where=den>1e-12)
        obs=known&np.isfinite(u)&np.isfinite(v)
        for j,(uu,vv) in enumerate(((1,0),(0,1),(1,1),(0,0))):
            k=obs&(u==uu)&(v==vv)
            if k.sum()>=5:groups[i,j]=a[k].mean(0)
        ok=known&np.isfinite(t)
        if ok.sum()<20 or min((t[ok]==1).sum(),(t[ok]==0).sum())<5:continue
        zz=np.column_stack([a[ok],t[ok]]);z=zz-zz.mean(0)
        den=np.linalg.norm(z[:,:f],axis=0)*np.linalg.norm(z[:,-1])
        raw[i]=np.divide(z[:,:f].T@z[:,-1],den,out=np.full(f,np.nan),where=den>1e-12)
        c=np.column_stack([np.ones(ok.sum()),logit(np.clip(s[ok],1e-9,1-1e-9)),vr[ok],tr[ok]])
        if np.linalg.matrix_rank(c)<4:continue
        r=zz-c@np.linalg.lstsq(c,zz,rcond=None)[0]
        den=np.linalg.norm(r[:,:f],axis=0)*np.linalg.norm(r[:,-1])
        partial[i]=np.divide(r[:,:f].T@r[:,-1],den,out=np.full(f,np.nan),where=den>1e-10)
    a=_mean(partial);b=_mean(raw);g=_mean(groups);rho=_mean(np.abs(corr))
    halves=[partial[:n//2],partial[n//2:]]
    h=[_mean(v) for v in halves];hd=[np.isfinite(v).sum(0) for v in halves]
    days=np.isfinite(partial).sum(0)
    rec={k:dict(partial=float(a[j]),raw=float(b[j]),days=int(days[j]),halves=[float(v[j]) for v in h],half_days=[int(v[j]) for v in hd],
          group_means=dict(zip(("up_only","down_only","both","neither"),map(float,g[:,j]))),
          group_days=dict(zip(("up_only","down_only","both","neither"),map(int,np.isfinite(groups[:,:,j]).sum(0)))),p=p_two(partial[:,j])) for j,k in enumerate(names)}
    ids=[];rejected={}
    for j in sorted(range(f),key=lambda j:(-abs(a[j]) if np.isfinite(a[j]) else np.inf,names[j])):
        if days[j]<100 or not np.isfinite(a[j]) or abs(a[j])<.01 or min(v[j] for v in hd)<40 or any(np.sign(v[j])!=np.sign(a[j]) for v in h):
            rejected[names[j]]="WEAK_OR_UNSTABLE";continue
        if any(not np.isfinite(rho[j,k]) or rho[j,k]>=.85 for k in ids):
            rejected[names[j]]="REDUNDANT";continue
        if len(ids)>=5:rejected[names[j]]="TERM_LIMIT";continue
        ids.append(j)
    return ids,np.sign(a[ids]),dict(features=rec,selected=[names[j] for j in ids],rejected=rejected,absolute_corr=rho.tolist())

def fit_exclusive(x,y,d,e,min_names):
    m=fit_binary(x,exclusive_target(y,d),e,min_names)
    return m,audit(m)

def fit_dual(x,y,d,e,min_names):
    ok=np.isfinite(y)&np.isfinite(d)
    a=np.where(ok,((y==1)&(d==0)).astype(float),np.nan)
    b=np.where(ok,((y==0)&(d==1)).astype(float),np.nan)
    ma=fit_binary(x,a,e,min_names);mb=fit_binary(x,b,e,min_names)
    return (ma,mb),dict(up_only=audit(ma),down_only=audit(mb))

def predict_dual(m,x,e):
    return predict_binary(m[0],x,e)-predict_binary(m[1],x,e)
