"""Joint occurrence model: both-hit is distinct, never a first-hit label."""
import numpy as np
from .direction_path_v41 import fit_binary,predict_binary
from .winner_v39 import p_two

PAIRS=(("L01","shock"),("L01","range"),("L01","D04"),("L01","L05"),("L07","L05"),("L10","L12"),("G03","D03"),("G01","shock"))

def encode(up,down):
    return np.where(np.isfinite(up)&np.isfinite(down),up+2*down,np.nan)

def expand(x,names):
    return np.concatenate([x,np.stack([x[...,names.index(a)]*x[...,names.index(b)] for a,b in PAIRS],axis=-1)],axis=-1)

def weights(x,z,e):
    ok=e&np.isfinite(z)&np.isfinite(x).all(-1)
    n=ok.sum(1);ok[n<100]=False
    if (n>=100).sum()<100:raise ValueError("Insufficient training days")
    w=np.broadcast_to(1/np.maximum(n,1)[:,None],ok.shape)[ok].copy()
    w*=len(w)/w.sum()
    return ok,w

def prevalence(x,z,e):
    ok,w=weights(x,z,e)
    return np.bincount(z[ok].astype(int),weights=w,minlength=4)/w.sum()

def fit_multi(x,z,e,both):
    from sklearn.linear_model import LogisticRegression
    ok,w=weights(x,z,e)
    a=x[ok];y=z[ok].astype(int)
    expected=[0,1,2,3] if both else [0,1,2]
    if list(np.unique(y))!=expected:raise ValueError("Unexpected classes")
    mu=np.average(a,axis=0,weights=w);sd=np.sqrt(np.average((a-mu)**2,axis=0,weights=w));sd[sd<1e-12]=1
    model=LogisticRegression(C=.1,max_iter=400,tol=1e-5,solver="lbfgs").fit(((a-mu)/sd).astype(np.float32),y,sample_weight=w)
    if np.any(model.n_iter_>=400):raise ValueError("Multinomial convergence")
    return dict(model=model,mu=mu,sd=sd,days=int(ok.any(1).sum()),rows=int(ok.sum()))

def predict_multi(m,x,e):
    out=np.full((*e.shape,4),np.nan)
    for i,(a,b) in enumerate(zip(x,e)):
        ok=b&np.isfinite(a).all(1)
        if ok.any():
            p=np.zeros((ok.sum(),4))
            p[:,m["model"].classes_]=m["model"].predict_proba(((a[ok]-m["mu"])/m["sd"]).astype(np.float32))
            out[i,ok]=p
    return out

def fit_factor(x,z,e,both):
    any_event=np.where(np.isfinite(z),(z>0).astype(float),np.nan)
    exclusive=np.where((z==1)|(z==2),(z==1).astype(float),np.nan)
    m={"any":fit_binary(x,any_event,e,100),"direction":fit_binary(x,exclusive,e,20)}
    if both:m["both"]=fit_binary(x,np.where(z>0,(z==3).astype(float),np.nan),e,20)
    return m

def reconstruct(a,b,d):
    ex=a*(1-b)
    return np.stack([1-a,ex*d,ex*(1-d),a*b],axis=-1)

def predict_factor(m,x,e):
    a=predict_binary(m["any"],x,e)
    b=predict_binary(m["both"],x,e) if "both" in m else np.where(e,0.,np.nan)
    d=predict_binary(m["direction"],x,e)
    return reconstruct(a,b,d)

def scores(p):
    ex=p[...,1]+p[...,2]
    d=np.divide(p[...,1],ex,out=np.full(ex.shape,np.nan),where=ex>0)
    return {"U":p[...,1]+p[...,3],"D":d,"E":p[...,1]-p[...,2],"X":p[...,1]}

def calibration(p,z,e,base,min_names):
    brier=[];conditional=[]
    q=scores(p)["D"];u=scores(p)["U"]
    for a,t,m,d,s in zip(p,z,e,q,u):
        ok=m&np.isfinite(t)&np.isfinite(a).all(-1)
        if ok.sum()>=min_names:
            y=np.eye(4)[t[ok].astype(int)]
            brier.append([np.sum((a[ok]-y)**2,axis=1).mean(),np.sum((base-y)**2,axis=1).mean(),
                          np.mean((s[ok]-(y[:,1]+y[:,3]))**2),np.mean((base[1]+base[3]-(y[:,1]+y[:,3]))**2)])
        k=ok&((t==1)|(t==2))&np.isfinite(d)
        if k.sum()>=20 and base[1]+base[2]>0:
            v=t[k]==1
            conditional.append([np.mean((d[k]-v)**2),np.mean((base[1]/(base[1]+base[2])-v)**2)])
    out={"days":len(brier),"conditional_days":len(conditional)}
    if brier:out.update(dict(zip(("joint_brier","constant_joint","up_brier","constant_up"),np.mean(brier,axis=0).tolist())))
    if conditional:out.update(dict(zip(("direction_brier","constant_direction"),np.mean(conditional,axis=0).tolist())))
    return out

def audit(m):
    return dict(coef=m["model"].coef_.tolist(),intercept=m["model"].intercept_.tolist(),mu=m["mu"].tolist(),sd=m["sd"].tolist(),days=m["days"],rows=m["rows"])
