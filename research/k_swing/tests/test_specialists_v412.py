import numpy as np
from research.k_swing.discovery_v26.specialists_v412 import add_changes,split,contrasts,fit_expert,combine,swaps

def test_changes_prefix():
    rng=np.random.default_rng(412)
    w=rng.normal(size=(50,10,2));x=rng.normal(size=(50,10,1))
    a,n=add_changes(w,x,["W01","W08"],["range"])
    b,_=add_changes(w[:30],x[:30],["W01","W08"],["range"])
    np.testing.assert_allclose(a[:30],b,equal_nan=True)
    assert n[-1]=="range_change20"
    assert np.isnan(a[:20,...,-1]).all()
    np.testing.assert_allclose(a[20:,...,-1],x[20:,...,0]-x[:-20,...,0],rtol=1e-6)

def test_specialists_fixed_budget():
    rng=np.random.default_rng(413)
    shape=(115,500);x=rng.uniform(-.5,.5,(*shape,2))
    p=rng.uniform(.1,.5,shape);e=np.ones(shape,bool)
    v=rng.uniform(-.5,.5,shape);t=rng.uniform(-.5,.5,shape)
    hi,low=split(p,e,100)
    assert hi.sum()==115*25 and np.array_equal(hi|low,e) and not (hi&low).any()
    y=(rng.random(shape)<np.clip(p+.6*x[...,0],.01,.99)).astype(float)
    d=(rng.random(shape)<.2).astype(float)
    fits={}
    for name,mask in (("high",hi),("low",low)):
        report=contrasts(p,y,d,mask,x,v,t)
        m,a=fit_expert(p,y,x,mask,["a","b"],report,"linear",5 if name=="high" else 20)
        assert m is not None and a["terms"][0]=="a"
        fits[name]=m
    q=combine(p,x,e,hi,low,fits)
    assert np.isfinite(q).all() and np.all((q>0)&(q<1))
    z=swaps(p,q,y,d,e,100)
    assert z["old_selected"]==z["new_selected"]==115*25
    assert z["added"]==z["removed"] and z["retained"]+z["added"]==z["new_selected"]
    assert z["added_observed"]==z["added"]
    np.testing.assert_array_equal(split(p,e,100)[0],hi)
