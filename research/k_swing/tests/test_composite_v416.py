import numpy as np
from scipy.special import expit,logit
from research.k_swing.discovery_v26.composite_v416 import screen,design,fit_composite,apply_composite,score_inputs
from research.k_swing.discovery_v26.specialists_v412 import split

def test_redundancy_and_composite():
    rng=np.random.default_rng(416)
    shape=(120,160)
    v=rng.normal(size=shape);t=rng.normal(size=shape)
    a=rng.normal(size=shape);b=rng.normal(size=shape)
    p=expit(.4*v+.2*t+.3*b-1)
    e=np.ones(shape,bool)
    x=np.stack([logit(p),a,a+.01*rng.normal(size=shape),b],axis=-1)
    y=(rng.random(shape)<expit(logit(p)+a)).astype(float)
    ids,info=screen(x,p,y,v,t,e,["base","a","copy","b"],100)
    assert len(set(ids)&{1,2})==1 and 0 not in ids
    assert info["absolute_corr"][1][2]>.99
    m,info=fit_composite(x,p,y,e,ids,["base","a","copy","b"],"nonlinear",100)
    assert m is not None
    q=apply_composite(m,x,p,e,100)
    assert np.max(np.abs(logit(q)-logit(p)))<=.250001
    h=apply_composite(m,x,p,e,100,high=True)
    hi,_=split(p,e,100)
    np.testing.assert_array_equal(h[~hi],p[~hi])
    assert np.isfinite(q).all()
    assert design(x,[1,2,3],True).shape[-1]==6

def test_daily_centering_and_prefix():
    rng=np.random.default_rng(417)
    p=rng.uniform(.1,.9,(12,20));e=p>.2
    x=rng.normal(size=(12,20,3));w=x[...,:1];n=x[...,1:2]
    a=score_inputs(p,p,p,p,x,w,n,e,[0,2])
    for i,m in enumerate(e):
        np.testing.assert_allclose(a[i,m].mean(0),0,atol=1e-6)
    z=score_inputs(p[:6],p[:6],p[:6],p[:6],x[:6],w[:6],n[:6],e[:6],[0,2])
    np.testing.assert_allclose(a[:6],z,equal_nan=True)
