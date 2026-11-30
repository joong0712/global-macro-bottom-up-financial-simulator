import numpy as np
import pandas as pd
import pytest
from research.k_swing.indicators_v26 import compute

def sample():
    rng = np.random.default_rng(26)
    idx = pd.bdate_range("2020-01-01", periods=250)
    c = pd.DataFrame(100*np.exp(np.cumsum(rng.normal(0,.02,(250,3)),axis=0)),index=idx)
    q = pd.DataFrame(rng.uniform(1e8,1e9,(250,3)),index=idx)
    m = pd.Series(rng.normal(0,.01,250),index=idx)
    return c,q,m

@pytest.mark.parametrize("n",[5,10,20,60])
def test_prefix_invariance(n):
    c,q,m=sample()
    full=compute(c,q,m,n)
    prefix=compute(c.iloc[:200],q.iloc[:200],m.iloc[:200],n)
    for k in full:
        pd.testing.assert_frame_equal(full[k].iloc[:200],prefix[k])

def test_monotone_and_flat():
    c,q,m=sample()
    c.iloc[:,0]=np.arange(len(c))+100.
    c.iloc[:,1]=100.
    out=compute(c,q,m)
    assert np.isclose(out["K01"].iloc[-1,0],1)
    assert np.isnan(out["K01"].iloc[-1,1])
    assert np.isnan(out["K02"].iloc[-1,0])
    assert np.isnan(out["K04"].iloc[-1,0])

def test_forbidden_dates():
    c,q,m=sample()
    idx=pd.bdate_range("2023-01-01",periods=len(c))
    c.index=q.index=m.index=idx
    with pytest.raises(ValueError,match="Forbidden"):
        compute(c,q,m)

def test_missing_window():
    c,q,m=sample()
    c.iloc[-2,0]=np.nan
    for v in compute(c,q,m).values():
        assert np.isnan(v.iloc[-1,0])

def test_scale_invariance():
    c,q,m=sample()
    a=compute(c,q,m)
    b=compute(c*10,q*100,m)
    for k in a:
        pd.testing.assert_frame_equal(a[k],b[k],check_exact=False,atol=1e-10,rtol=1e-10)
