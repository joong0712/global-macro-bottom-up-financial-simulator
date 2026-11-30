import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from research.k_swing.discovery_v26.path_v28 import compute,residual
from research.k_swing.discovery_v26.path_redundancy import pair_corr
from research.k_swing.discovery_v26.path_study import holm

def fixture():
    rng=np.random.default_rng(28)
    dates=pd.bdate_range("2023-01-02",periods=120)
    ret=rng.normal(.001,.015,(120,4))
    c=pd.DataFrame(100*np.exp(np.cumsum(ret,axis=0)),index=dates,columns=list("abcd"))
    o=c*np.exp(-rng.normal(.001,.01,c.shape))
    q=pd.DataFrame(rng.uniform(1e9,1e10,c.shape),index=dates,columns=c.columns)
    e=c.notna();k=c.pct_change(20,fill_method=None)
    return o,c,q,e,k

def test_path_known_concentration():
    o,c,q,e,k=fixture()
    f,_=compute(o,c,q,e,k)
    r=np.log(c.a/c.a.shift(1)).iloc[-20:]
    assert f["P01"].iloc[-1,0]==pytest.approx(r.sum()*(1-(r*r).sum()/r.abs().sum()**2))

def test_robust_impact():
    o,c,q,e,k=fixture()
    f,_=compute(o,c,q,e,k)
    d=np.log(c.a/o.a).iloc[-20:]
    imp=d/q.a.iloc[-20:]
    assert f["P06"].iloc[-1,0]==pytest.approx((imp[d>0].median()-(-imp[d<0]).median())*q.a.iloc[-20:].median())
    q.iloc[-3,0]=0
    assert np.isnan(compute(o,c,q,e,k)[0]["P06"].iloc[-1,0])

def test_prefix_and_dates():
    o,c,q,e,k=fixture()
    f,_=compute(o,c,q,e,k)
    c.iloc[100:]*=1.5
    q.iloc[100:]*=2
    changed,_=compute(o,c,q,e,k)
    for name in f:pd.testing.assert_frame_equal(f[name].iloc[:100],changed[name].iloc[:100])
    for z in (o,c,q,e,k):z.index=pd.bdate_range("2025-01-01",periods=120)
    with pytest.raises(ValueError,match="Outside"):compute(o,c,q,e,k)

def test_lagged_residual():
    rng=np.random.default_rng(28)
    m=pd.Series(rng.normal(0,.01,100))
    r=pd.DataFrame({"a":.001+2*m})
    r.iloc[80,0]+=.1
    e=residual(r,m)
    assert e.iloc[80,0]==pytest.approx(.1)
    assert e.iloc[79,0]==pytest.approx(0,abs=1e-12)

def test_pair_corr_exact():
    rng=np.random.default_rng(28)
    x=rng.integers(0,8,(250,2)).astype(float)
    z=rng.integers(0,8,(250,3)).astype(float)
    x[:15,0]=np.nan;z[10:40,0]=np.nan;z[:,2]=1
    c=pair_corr(x,z)
    for i in range(2):
        for j in range(2):
            mask=np.isfinite(x[:,i])&np.isfinite(z[:,j])
            assert c[i,j]==pytest.approx(spearmanr(x[mask,i],z[mask,j]).statistic)
    assert np.isnan(c[:,2]).all()

def test_holm_all_six():
    assert holm(dict(a=.001,b=.01,c=.02,d=.2,e=.5,f=1))==pytest.approx(dict(a=.006,b=.05,c=.08,d=.6,e=1,f=1))
