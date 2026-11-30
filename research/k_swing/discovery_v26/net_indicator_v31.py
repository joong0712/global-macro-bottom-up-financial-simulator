"""Train-only date-weighted linear indicator models."""
import numpy as np

def fit(x,net,loss,eligible):
    if x.ndim!=3 or x.shape[:2]!=net.shape or net.shape!=loss.shape or net.shape!=eligible.shape:
        raise ValueError("Shape mismatch")
    n=x.shape[-1]
    total=np.zeros(n+1); cross=np.zeros((n+1,n+1)); xy=np.zeros((n+1,2)); days=0; rows=0
    for a,b,c,e in zip(x,net,loss,eligible):
        mask=e&np.isfinite(a).all(axis=1)&np.isfinite(b)&np.isfinite(c)
        k=int(mask.sum())
        if k<100:continue
        z=np.column_stack([np.ones(k),a[mask]])
        y=np.column_stack([b[mask],c[mask]])
        total+=z.mean(axis=0);cross+=z.T@z/k;xy+=z.T@y/k
        days+=1;rows+=k
    if days<100:raise ValueError("Insufficient training days")
    mu=total[1:]/days
    cov=cross[1:,1:]/days-np.outer(mu,mu)
    sd=np.sqrt(np.maximum(np.diag(cov),0));sd[sd<1e-12]=1
    target=xy[0]/days
    rhs=(xy[1:]/days-np.outer(mu,target))/sd[:,None]
    coef=np.linalg.solve(cov/np.outer(sd,sd)+.01*np.eye(n),rhs)
    return {"mean":mu,"scale":sd,"intercept":target,"coef":coef,"days":days,"rows":rows}

def predict(model,x):
    if x.shape[-1]!=len(model["mean"]):raise ValueError("Feature mismatch")
    pred=((x-model["mean"])/model["scale"])@model["coef"]+model["intercept"]
    net=pred[...,0];risk=np.clip(pred[...,1],0,1)
    return {"N01":net,"N02":net-.05*risk,"N03":-risk},risk

def calibration(model,pred,risk,net,loss,eligible):
    out=[]
    for a,b,c,d,e in zip(pred,risk,net,loss,eligible):
        mask=e&np.isfinite(a)&np.isfinite(b)&np.isfinite(c)&np.isfinite(d)
        if mask.sum()<100:continue
        out.append([np.abs(a[mask]-c[mask]).mean(),np.abs(model["intercept"][0]-c[mask]).mean(),
                    ((b[mask]-d[mask])**2).mean(),((np.clip(model["intercept"][1],0,1)-d[mask])**2).mean()])
    if not out:return {"days":0}
    return dict(zip(("mae","constant_mae","brier","constant_brier"),np.mean(out,axis=0).tolist()),days=len(out))
