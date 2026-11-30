import numpy as np
import pandas as pd
from scipy.special import expit
from research.k_swing.discovery_v26.path_asymmetry_v418 import path_features,diagnose,fit_exclusive,fit_dual,predict_dual

def test_path_prefix_and_windows():
    rng=np.random.default_rng(418)
    r=pd.DataFrame(rng.normal(0,.02,(85,8)))
    cl=100*np.exp(r.cumsum());op=cl*np.exp(rng.normal(0,.01,r.shape))
    hi=np.maximum(cl,op)*1.01;lo=np.minimum(cl,op)*.99
    q=pd.DataFrame(rng.uniform(1e6,1e8,r.shape))
    a=dict(path_features(r,op,cl,hi,lo,q))
    b=dict(path_features(*(z.iloc[:60] for z in (r,op,cl,hi,lo,q))))
    assert len(a)==34
    for k in a:pd.testing.assert_frame_equal(a[k].iloc[:60],b[k],rtol=1e-6,atol=1e-7)
    parts=[v for k,v in a.items() if k.endswith("_ret")]
    np.testing.assert_allclose(sum(parts).iloc[19:],r.rolling(20).sum().iloc[19:],atol=1e-12)
    np.testing.assert_allclose(a["T01_02_ret"].iloc[2:],r.shift(1).rolling(2).sum().iloc[2:])

def test_direction_controlled_diagnostics():
    rng=np.random.default_rng(419);shape=(120,150)
    v=rng.normal(size=shape);q=rng.normal(size=shape);z=rng.normal(size=shape)
    p=expit(.3*v+.2*q+.1*z)
    s=rng.uniform(-.5,.5,shape);t=rng.uniform(-.5,.5,shape)
    y=(rng.random(shape)<expit(5*s)).astype(float);d=1-y
    e=np.ones(shape,bool)
    x=np.stack([s,s+.001*t,t],axis=-1)
    ids,signs,info=diagnose(x,p,y,d,e,v,q,["a","copy","noise"])
    assert len(set(ids)&{0,1})==1
    assert signs[0]==1 and info["absolute_corr"][0][1]>.99
    model,_=fit_exclusive(x,y,d,e,20)
    assert model["days"]==120
    dual,_=fit_dual(x,y,d,e,20)
    pred=predict_dual(dual,x,e)
    assert np.isfinite(pred).all() and np.abs(pred).max()<=1
