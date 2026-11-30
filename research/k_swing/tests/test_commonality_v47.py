import numpy as np
from research.k_swing.discovery_v26.commonality_v47 import exclusive,controlled_day,select_terms,composite,matched_uplift,paired_precision

def test_exclusive():
    np.testing.assert_allclose(exclusive(np.array([1,0,1,0,np.nan]),np.array([0,1,1,0,0])),[1,0,np.nan,np.nan,np.nan],equal_nan=True)

def test_controls():
    rng=np.random.default_rng(47)
    n=900;v=rng.uniform(-.5,.5,n);q=rng.uniform(-.5,.5,n)
    z=rng.normal(size=n);y=(z>0).astype(float)
    a=np.column_stack([z,np.ones(n)])
    eff,raw,k=controlled_day(a,y,np.ones(n,bool),v,q,100,5)
    assert k==n and eff[0]>.7 and np.isnan(eff[1])
    names=["signal","vol20","other"]
    terms=select_terms(np.tile([.2,.9,-.1],(100,1)),names)
    assert [(x[0],x[1]) for x in terms]==[("signal",1),("other",-1)]
    x=np.zeros((2,4,3));x[:,:,0]=np.arange(4);x[:,:,1]=np.arange(4)
    d,m=composite(x,np.ones((2,4),bool),names,terms)
    assert np.all(np.diff(d,axis=1)>0) and np.all(np.diff(m,axis=1)>0)

def test_matched_censoring_and_uplift():
    n=100
    s=np.arange(n,dtype=float)[None,:];e=np.ones(s.shape,bool)
    v=np.zeros_like(s);q=np.zeros_like(s)
    y=np.zeros_like(s);y[0,-5:]=1;d=np.zeros_like(s)
    m,daily=matched_uplift(s,y,d,e,v,q,100)
    assert m["selected"]==5 and m["matched"]==5 and m["precision"]==1
    assert np.isclose(m["expected"],.05) and np.isclose(m["delta"],.95)
    assert m["exclusive_up"]==1
    y[0,-5:]=np.nan
    m,daily=matched_uplift(s,y,d,e,v,q,100)
    assert m["selected"]==5 and m["observed"]==0 and m["matched"]==0
    assert paired_precision(np.array([.2,.3]),np.array([.1,.2]))["days"]==2
