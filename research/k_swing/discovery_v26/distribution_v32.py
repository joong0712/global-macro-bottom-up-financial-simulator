"""Fixed linear/tree distribution predictors. No tuning or test outcomes in fit."""
import numpy as np
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.exceptions import ConvergenceWarning
import warnings

def targets(gross,net):
    cls=np.where(gross<=-.05,0,np.where(gross>=.05,2,1))
    return cls,np.maximum(net,0),np.maximum(-net,0)

def training_rows(x,gross,net,eligible):
    if x.ndim!=3 or x.shape[:2]!=gross.shape or gross.shape!=net.shape or gross.shape!=eligible.shape:raise ValueError("Shape mismatch")
    mask=eligible&np.isfinite(x).all(axis=-1)&np.isfinite(gross)&np.isfinite(net)
    counts=mask.sum(axis=1)
    mask[counts<100]=False
    days=int((counts>=100).sum())
    if days<100:raise ValueError("Insufficient training days")
    a=x[mask];g=gross[mask];n=net[mask]
    w=np.broadcast_to(1/np.maximum(counts,1)[:,None],mask.shape)[mask].copy()
    w*=len(w)/w.sum()
    return a,g,n,w,days

def fit(x,gross,net,eligible,method):
    a,g,n,w,days=training_rows(x,gross,net,eligible)
    mu=np.average(a,axis=0,weights=w)
    sd=np.sqrt(np.average((a-mu)**2,axis=0,weights=w));sd[sd<1e-12]=1
    z=((a-mu)/sd).astype(np.float32)
    cls,pos,neg=targets(g,n)
    if set(np.unique(cls))!={0,1,2}:raise ValueError("Missing training class")
    if method=="linear":
        c=LogisticRegression(C=.1,solver="lbfgs",max_iter=400,tol=1e-5,random_state=20261130)
        with warnings.catch_warnings():
            warnings.simplefilter("error",ConvergenceWarning)
            c.fit(z,cls,sample_weight=w)
        p=Ridge(alpha=.01*len(w)).fit(z,pos,sample_weight=w)
        l=Ridge(alpha=.01*len(w)).fit(z,neg,sample_weight=w)
    elif method=="tree":
        from lightgbm import LGBMClassifier,LGBMRegressor
        kw=dict(n_estimators=120,learning_rate=.05,num_leaves=15,max_depth=4,min_child_samples=200,
                reg_lambda=1.,subsample=1.,colsample_bytree=1.,deterministic=True,force_col_wise=True,
                n_jobs=2,random_state=20261130,verbosity=-1)
        c=LGBMClassifier(objective="multiclass",num_class=3,**kw).fit(z,cls,sample_weight=w)
        p=LGBMRegressor(objective="regression",**kw).fit(z,pos,sample_weight=w)
        l=LGBMRegressor(objective="regression",**kw).fit(z,neg,sample_weight=w)
    else:raise ValueError("Unknown method")
    if not np.array_equal(c.classes_,[0,1,2]):raise ValueError("Unexpected class order")
    return dict(mean=mu,scale=sd,classifier=c,pos=p,neg=l,days=days,rows=len(w),
                base_prob=np.bincount(cls,weights=w,minlength=3)/w.sum(),base_net=float(np.average(n,weights=w)),method=method)

def predict(model,x,eligible):
    mask=eligible&np.isfinite(x).all(axis=-1)
    prob=np.full((*eligible.shape,3),np.nan);pos=np.full(eligible.shape,np.nan);neg=pos.copy()
    for i in range(len(x)):
        if not mask[i].any():continue
        z=((x[i,mask[i]]-model["mean"])/model["scale"]).astype(np.float32)
        if model["method"]=="tree":
            p=model["classifier"].booster_.predict(z,num_threads=2)
            gain=model["pos"].booster_.predict(z,num_threads=2)
            loss=model["neg"].booster_.predict(z,num_threads=2)
        else:
            p=model["classifier"].predict_proba(z)
            gain=model["pos"].predict(z)
            loss=model["neg"].predict(z)
        if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(axis=1),1,atol=1e-6):
            raise ValueError("Invalid probability output")
        prob[i,mask[i]]=p
        pos[i,mask[i]]=np.maximum(gain,0)
        neg[i,mask[i]]=np.maximum(loss,0)
    down,up=prob[...,0],prob[...,2]
    scores={"N04":up,"N05":-down,"N06":np.log((up+.05)/(down+.05)),
            "N07":np.log((pos+.005)/(neg+.005)),"N10":pos-neg}
    return scores,prob

def calibration(model,prob,pred_net,gross,net,eligible):
    rows=[];bins=np.zeros((3,10,3))
    for p,n,g,y,e in zip(prob,pred_net,gross,net,eligible):
        mask=e&np.isfinite(p).all(axis=-1)&np.isfinite(n)&np.isfinite(g)&np.isfinite(y)
        if mask.sum()<100:continue
        q=p[mask];cls,_,_=targets(g[mask],y[mask]);actual=np.eye(3)[cls]
        base=np.broadcast_to(model["base_prob"],q.shape)
        sq=(q-actual)**2;bsq=(base-actual)**2
        rows.append([sq.sum(axis=1).mean(),bsq.sum(axis=1).mean(),
                     -np.log(np.clip(q[np.arange(len(cls)),cls],1e-12,1)).mean(),
                     -np.log(np.clip(base[np.arange(len(cls)),cls],1e-12,1)).mean(),
                     np.abs(n[mask]-y[mask]).mean(),np.abs(model["base_net"]-y[mask]).mean(),
                     *sq.mean(axis=0),*bsq.mean(axis=0)])
        for k in range(3):
            j=np.minimum((q[:,k]*10).astype(int),9)
            bins[k,:,0]+=np.bincount(j,minlength=10)
            bins[k,:,1]+=np.bincount(j,weights=q[:,k],minlength=10)
            bins[k,:,2]+=np.bincount(j,weights=actual[:,k],minlength=10)
    if not rows:return {"days":0,"bins":[]}
    keys=("brier","constant_brier","log_loss","constant_log_loss","mae","constant_mae",
          "brier_down","brier_mid","brier_up","constant_brier_down","constant_brier_mid","constant_brier_up")
    out=dict(zip(keys,np.mean(rows,axis=0).tolist()),days=len(rows))
    out["bins"]=[dict(cls=k,bin=j,count=int(c),mean_pred=float(s/c) if c else None,observed=float(a/c) if c else None)
                 for k in range(3) for j,(c,s,a) in enumerate(bins[k])]
    return out
