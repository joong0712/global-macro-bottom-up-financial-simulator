import numpy as np
import pandas as pd
from research.k_swing.discovery_v26.direction_path_v41 import signed_features,fit_two,predict_two,partial_lag,conditional_brier

def test_signed_features_causal():
    rng=np.random.default_rng(41)
    r=pd.DataFrame(rng.normal(0,.02,(65,3)))
    q=pd.DataFrame(rng.uniform(1,10,(65,3)))
    cl=100*np.exp(r.cumsum());hi=cl*1.01;lo=cl*.99
    args=(r,q-5,q,cl,hi,lo,r)
    a=signed_features(*args);b=signed_features(*(z.iloc[:45] for z in args))
    assert len(a)==6
    for k in a:pd.testing.assert_frame_equal(a[k].iloc[:45],b[k])
    for k in ("D01","D02","D03","D06"):assert a[k].abs().max().max()<=1+1e-10

def test_factorization_and_controls():
    rng=np.random.default_rng(41)
    x=rng.normal(size=(105,110,3));v=x[:,:,0]
    y=np.where(v>.5,2,np.where(v<-.5,0,1)).astype(float)
    e=np.ones(y.shape,bool)
    models=fit_two(x[:100],y[:100],e[:100])
    s,p,u=predict_two(models,x[100:],e[100:])
    np.testing.assert_allclose(p.sum(-1),1)
    np.testing.assert_allclose(s["E"],p[...,2]-p[...,0])
    assert np.corrcoef(s["D"].ravel(),v[100:].ravel())[0,1]>.7
    c=conditional_brier(u,y[100:],e[100:],models[1]["base"])
    assert c["brier"]<c["constant_brier"]
    z=rng.normal(size=100);b=(z>0).astype(float);q=rng.random(100);w=rng.random(100)
    assert partial_lag(z,b,q,w,np.ones(100,bool),True)>.5
    assert np.isnan(partial_lag(z,b,q,q,np.ones(100,bool),True))
