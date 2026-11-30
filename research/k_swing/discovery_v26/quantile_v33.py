"""Fixed causal quantile engine; fit receives only chronological training rows."""
import numpy as np
from .distribution_v32 import training_rows

ALPHAS=(.1,.5,.9)
TREE_KW=dict(n_estimators=120,learning_rate=.05,num_leaves=15,max_depth=4,min_child_samples=200,
             reg_lambda=1.,subsample=1.,colsample_bytree=1.,deterministic=True,force_col_wise=True,
             n_jobs=2,random_state=20261130,verbosity=-1)

def weighted_quantiles(y,w):
    i=np.argsort(y,kind="stable")
    c=np.cumsum(w[i]);c/=c[-1]
    return y[i][np.searchsorted(c,ALPHAS,side="left")]

def fit(x,gross,net,eligible):
    from lightgbm import LGBMRegressor
    a,g,n,w,days=training_rows(x,gross,net,eligible)
    mu=np.average(a,axis=0,weights=w)
    sd=np.sqrt(np.average((a-mu)**2,axis=0,weights=w));sd[sd<1e-12]=1
    z=((a-mu)/sd).astype(np.float32)
    models=[LGBMRegressor(objective="quantile",alpha=q,**TREE_KW).fit(z,n,sample_weight=w) for q in ALPHAS]
    return dict(mean=mu,scale=sd,models=models,base=weighted_quantiles(n,w),days=days,rows=len(w))

def fit_downside(x,gross,net,eligible):
    from lightgbm import LGBMClassifier
    a,g,n,w,days=training_rows(x,gross,net,eligible)
    mu=np.average(a,axis=0,weights=w)
    sd=np.sqrt(np.average((a-mu)**2,axis=0,weights=w));sd[sd<1e-12]=1
    z=((a-mu)/sd).astype(np.float32)
    cls=np.where(g<=-.05,0,np.where(g>=.05,2,1))
    if set(np.unique(cls))!={0,1,2}:raise ValueError("Missing training class")
    model=LGBMClassifier(objective="multiclass",num_class=3,**TREE_KW).fit(z,cls,sample_weight=w)
    if not np.array_equal(model.classes_,[0,1,2]):raise ValueError("Unexpected class order")
    return dict(mean=mu,scale=sd,model=model,days=days,rows=len(w))

def predict_downside(model,x,eligible):
    mask=eligible&np.isfinite(x).all(axis=-1)
    out=np.full(eligible.shape,np.nan)
    for i in range(len(x)):
        if not mask[i].any():continue
        z=((x[i,mask[i]]-model["mean"])/model["scale"]).astype(np.float32)
        p=model["model"].booster_.predict(z,num_threads=2)
        if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(axis=1),1,atol=1e-6):raise ValueError("Invalid probabilities")
        out[i,mask[i]]=-p[:,0]
    return out

def scores_from_quantiles(raw):
    q=np.sort(raw,axis=-1)
    lo,mid,hi=q[...,0],q[...,1],q[...,2]
    return {"Q01":lo,"Q02":mid,"Q03":mid+.5*np.minimum(lo,0),"Q04":-(hi-lo)},q

def predict(model,x,eligible):
    mask=eligible&np.isfinite(x).all(axis=-1)
    raw=np.full((*eligible.shape,3),np.nan)
    for i in range(len(x)):
        if not mask[i].any():continue
        z=((x[i,mask[i]]-model["mean"])/model["scale"]).astype(np.float32)
        raw[i,mask[i]]=np.column_stack([m.booster_.predict(z,num_threads=2) for m in model["models"]])
    if not np.isfinite(raw[mask]).all():raise ValueError("Nonfinite prediction")
    scores,q=scores_from_quantiles(raw)
    return scores,q,raw

def pinball(y,q,a):
    d=y-q
    return np.maximum(a*d,(a-1)*d)

def calibration(model,q,raw,net,eligible):
    rows=[]
    for p,r,y,e in zip(q,raw,net,eligible):
        ok=e&np.isfinite(p).all(axis=-1)&np.isfinite(r).all(axis=-1)&np.isfinite(y)
        if ok.sum()<100:continue
        y=y[ok];p=p[ok];r=r[ok]
        rows.append([*[pinball(y,p[:,j],a).mean() for j,a in enumerate(ALPHAS)],
                     *[pinball(y,model["base"][j],a).mean() for j,a in enumerate(ALPHAS)],
                     *[(y<=p[:,j]).mean() for j in range(3)],
                     ((y>=p[:,0])&(y<=p[:,2])).mean(),(p[:,2]-p[:,0]).mean(),
                     ((r[:,0]>r[:,1])|(r[:,1]>r[:,2])).mean()])
    if not rows:return {"days":0}
    keys=("pinball10","pinball50","pinball90","constant10","constant50","constant90",
          "coverage10","coverage50","coverage90","interval_coverage","interval_width","raw_crossing")
    return dict(zip(keys,np.mean(rows,axis=0).tolist()),days=len(rows))
