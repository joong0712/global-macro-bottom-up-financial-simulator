"""Nonlinear winner-event study, with fixed model capacity and no search."""
import numpy as np
from .winner_v39 import p_two

PAIRS=(("L01","shock"),("L01","range"),("L01","D04"),("L01","L05"),
       ("L04","L06"),("L07","L05"),("L10","L12"),("G03","D03"))

def products(x,names):
    return np.stack([x[:,:,names.index(a)]*x[:,:,names.index(b)] for a,b in PAIRS],axis=-1)

def fit_tree(x,y,e,min_names,depth):
    from lightgbm import LGBMClassifier
    if depth not in (1,4):raise ValueError("Unregistered depth")
    ok=e&np.isfinite(y)&np.isfinite(x).all(-1)
    n=ok.sum(1);ok[n<min_names]=False
    if (n>=min_names).sum()<100:raise ValueError("Insufficient training days")
    a=x[ok].astype(np.float32);b=y[ok].astype(int)
    if set(np.unique(b))!={0,1}:raise ValueError("Missing class")
    w=np.broadcast_to(1/np.maximum(n,1)[:,None],ok.shape)[ok].copy();w*=len(w)/w.sum()
    model=LGBMClassifier(objective="binary",n_estimators=120,learning_rate=.05,max_depth=depth,
        num_leaves=2 if depth==1 else 15,min_child_samples=200,reg_lambda=1,n_jobs=2,
        deterministic=True,force_col_wise=True,random_state=20261130,verbosity=-1)
    model.fit(a,b,sample_weight=w)
    if not np.array_equal(model.classes_,[0,1]):raise ValueError("Class order")
    return dict(model=model,base=float(np.average(b,weights=w)),gain=model.booster_.feature_importance(importance_type="gain").tolist())

def predict_tree(m,x,e):
    out=np.full(e.shape,np.nan)
    # Chunk by dates to bound memory and avoid thousands of tiny calls.
    for i in range(0,len(x),20):
        a=x[i:i+20];ok=e[i:i+20]&np.isfinite(a).all(-1)
        if ok.any():out[i:i+20][ok]=m["model"].predict_proba(a[ok].astype(np.float32))[:,1]
    return out

def fit_two_tree(x,classes,e,depth):
    extreme=np.where(np.isfinite(classes),(classes!=1).astype(float),np.nan)
    direction=np.where(extreme==1,(classes==2).astype(float),np.nan)
    return fit_tree(x,extreme,e,100,depth),fit_tree(x,direction,e,20,depth)

def predict_two_tree(models,x,e):
    extreme=predict_tree(models[0],x,e);up=predict_tree(models[1],x,e)
    p=np.stack([extreme*(1-up),1-extreme,extreme*up],axis=-1)
    return {"D":2*up-1,"E":extreme*(2*up-1),"U":extreme*up},p,up

def joint_day(a,b,y,v,q,e,surge):
    ok=e&np.isfinite(a)&np.isfinite(b)&np.isfinite(y)&np.isfinite(v)&np.isfinite(q)
    a,b,y,v,q=[z[ok] for z in (a,b,y,v,q)]
    bins=np.zeros((9,3),float);bins[:,2]=np.nan
    ai=np.digitize(a,[-1/6,1/6]);bi=np.digitize(b,[-1/6,1/6])
    for j in range(9):
        m=(3*ai+bi)==j;n=int(m.sum());wins=int((y[m]==1).sum())
        bins[j,:2]=[n,wins]
        if n>=5:bins[j,2]=wins/n
    if len(y)<20 or min((y==0).sum(),(y==1).sum())<(5 if surge else 1):return bins,np.nan
    c=np.column_stack([np.ones(len(y)),v,q,a,b])
    if np.linalg.matrix_rank(c)!=5:return bins,np.nan
    z=np.column_stack([a*b,y]);rr=z-c@np.linalg.lstsq(c,z,rcond=None)[0]
    den=np.linalg.norm(rr[:,0])*np.linalg.norm(rr[:,1])
    return bins,float(rr[:,0]@rr[:,1]/den) if den>1e-10 else np.nan

def paired_brier(p,base,y,e,conditional=False):
    vals=np.full(len(y),np.nan)
    for i,(a,b,t,m) in enumerate(zip(p,base,y,e)):
        ok=m&np.isfinite(t)
        if conditional:ok&=t!=1
        if a.ndim==2:
            ok&=np.isfinite(a).all(-1)&np.isfinite(b).all(-1)
            if ok.sum()<100:continue
            z=np.eye(3)[t[ok].astype(int)]
            vals[i]=np.mean(np.sum((a[ok]-z)**2-(b[ok]-z)**2,axis=1))
        else:
            ok&=np.isfinite(a)&np.isfinite(b)
            if ok.sum()<20:continue
            z=(t[ok]==2) if conditional else t[ok]
            vals[i]=np.mean((a[ok]-z)**2-(b[ok]-z)**2)
    good=np.isfinite(vals)
    return dict(days=int(good.sum()),delta=float(vals[good].mean()) if good.any() else None,p_descriptive=p_two(vals))
