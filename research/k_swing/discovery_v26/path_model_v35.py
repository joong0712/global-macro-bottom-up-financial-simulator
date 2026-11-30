"""Chronological path indicator models, no future labels in prediction."""
import numpy as np
from sklearn.linear_model import Ridge
from .quantile_v33 import TREE_KW

def fit(x,y,eligible,method):
    mask=eligible&np.isfinite(x).all(-1)&np.isfinite(y).all(-1)
    counts=mask.sum(1);mask[counts<100]=False
    days=int((counts>=100).sum())
    if days<100:raise ValueError("Insufficient training days")
    a=x[mask];b=y[mask]
    w=np.broadcast_to(1/np.maximum(counts,1)[:,None],mask.shape)[mask].copy()
    w*=len(w)/w.sum()
    mu=np.average(a,axis=0,weights=w);sd=np.sqrt(np.average((a-mu)**2,axis=0,weights=w));sd[sd<1e-12]=1
    z=((a-mu)/sd).astype(np.float32)
    if method=="linear":
        models=[Ridge(alpha=.01*len(w)).fit(z,b[:,k],sample_weight=w) for k in range(5)]
    elif method=="tree":
        from lightgbm import LGBMClassifier,LGBMRegressor
        if set(np.unique(b[:,0]))!={0,1}:raise ValueError("Missing target class")
        models=[LGBMClassifier(objective="binary",**TREE_KW).fit(z,b[:,0].astype(int),sample_weight=w)]
        models.extend(LGBMRegressor(objective="regression",**TREE_KW).fit(z,b[:,k],sample_weight=w) for k in range(1,5))
    else:raise ValueError("Unknown model")
    return dict(models=models,mean=mu,scale=sd,base=np.average(b,axis=0,weights=w),days=days,rows=len(w),method=method)

def predict(model,x,eligible):
    mask=eligible&np.isfinite(x).all(-1)
    out=np.full((*eligible.shape,5),np.nan)
    for i in range(len(x)):
        if not mask[i].any():continue
        z=((x[i,mask[i]]-model["mean"])/model["scale"]).astype(np.float32)
        if model["method"]=="tree":
            p=np.column_stack([m.booster_.predict(z,num_threads=2) for m in model["models"]])
        else:p=np.column_stack([m.predict(z) for m in model["models"]])
        out[i,mask[i]]=p
    out[...,0]=np.clip(out[...,0],0,1)
    out[...,1:3]=np.maximum(out[...,1:3],0)
    out[...,4]=np.clip(out[...,4],1,11)
    if not np.isfinite(out[mask]).all():raise ValueError("Nonfinite predictions")
    p,mfe,mae,net,time=np.moveaxis(out,-1,0)
    return {"A01":p,"A02":mfe,"A03":-mae,"A04":net,"A05":np.log((mfe+.005)/(mae+.005)),"A06":-time},out

def calibration(model,pred,y,eligible):
    rows=[]
    for p,t,e in zip(pred,y,eligible):
        ok=e&np.isfinite(p).all(-1)&np.isfinite(t).all(-1)
        if ok.sum()<100:continue
        a=p[ok];b=t[ok];c=model["base"]
        rows.append([((a[:,0]-b[:,0])**2).mean(),((c[0]-b[:,0])**2).mean(),*np.abs(a[:,1:]-b[:,1:]).mean(0),*np.abs(c[1:]-b[:,1:]).mean(0)])
    if not rows:return {"days":0}
    return dict(zip(("brier","constant_brier","mfe_mae","mae_mae","net_mae","time_mae","constant_mfe","constant_mae","constant_net","constant_time"),np.mean(rows,axis=0).tolist()),days=len(rows))
