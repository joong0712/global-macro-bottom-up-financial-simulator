import numpy as np
from research.k_swing.discovery_v26.evolution_v48 import magnitude_mask,conditional_score,paired_days,compare,gate,fit_conditional
from research.k_swing.discovery_v26.probability_v46 import selected_indices
from research.k_swing.discovery_v26.formula_v45 import predict_formula

def test_magnitude_then_direction():
    m=np.arange(100,dtype=float)[None,:];d=-m;e=np.ones(m.shape,bool)
    chosen=magnitude_mask(m,e)
    assert chosen.sum()==20 and chosen[0,80:].all()
    s=conditional_score(m,d,e)
    np.testing.assert_array_equal(selected_indices(s[0],e[0],.05),np.arange(80,85))
    assert np.isnan(conditional_score(m,np.ones_like(m),e)).all()
    y=np.zeros_like(m);down=y.copy()
    y[0,80:83]=1;down[0,82:84]=1
    a,counts=paired_days(s,y,down,e,100)
    assert counts==dict(up_only=2,down_only=1,both=1,neither=1)
    assert np.isclose(a[0,0],.6) and np.isclose(a[0,1],2/3)
    assert compare(a,a)["up"]["delta"]==0

def test_gate():
    d={"top":{"0.05":{"days":150,"observed":2000,"coverage":.98,"lift":2.,"delta":.08,
        "down":.2,"base_down":.1,"p":.001}}}
    p={"up":{"days":150,"delta":.01,"p":.001},"exclusive":{"days":150,"delta":.04,"p":.001}}
    assert gate(d,4,True,p) is None
    assert gate(d,4,True,p,conditional=True) is None
    p["up"]["delta"]=-.03
    assert gate(d,4,True,p,conditional=True)=="UPWARD_PRECISION_LOSS"
    assert gate(d,4,True,p)=="NO_INCREMENTAL_UPLIFT"

def test_conditional_fit():
    rng=np.random.default_rng(48)
    x=rng.uniform(-.5,.5,(102,40,3))
    y=(x[:,:,0]>0).astype(float);e=np.ones(y.shape,bool)
    model,audit=fit_conditional(x[:100],y[:100],e[:100],["a","b","c"])
    assert audit["sample_rows"]==1600 and audit["sample_days"]==100
    p=predict_formula(model,x[100:],e[100:])
    assert np.isfinite(p).all()
    assert np.corrcoef(p.ravel(),y[100:].ravel())[0,1]>.5
    none,audit=fit_conditional(x[:99],y[:99],e[:99],["a","b","c"])
    assert none is None and audit["reason"]=="INSUFFICIENT_TRAINING"
