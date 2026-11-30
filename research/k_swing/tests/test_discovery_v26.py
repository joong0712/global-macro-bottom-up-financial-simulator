import numpy as np
import pandas as pd
import pytest
from research.k_swing.discovery_v26 import redundancy, patterns, predictive, incremental
from research.k_swing.discovery_v26.runner import labels, quantiles

def sample():
    dates=pd.bdate_range("2019-01-01",periods=45)
    idx=pd.MultiIndex.from_product([dates,range(120)],names=["date","ticker"])
    rng=np.random.default_rng(1)
    x=pd.Series(rng.normal(size=len(idx)),index=idx)
    return x

def test_redundancy():
    x=sample()
    a=redundancy.analyze(pd.DataFrame({"a":x,"b":-x}))
    assert a["cluster"].nunique()==1
    assert a["representatives"]==["a"]

def test_patterns():
    x=sample()
    a=patterns.analyze(x.rename("x").to_frame(),x*.1)
    assert a.query("period=='2019-2020'").rows.sum()==len(x)

def test_predictive():
    x=sample()
    a=predictive.analyze(x.rename("K01_20").to_frame(),pd.DataFrame({10:x}))
    assert a.iloc[0].ic==pytest.approx(1)
    assert a.iloc[0].days==45
    assert predictive.holm_primary(a).shape==(6,)

def test_incremental():
    x=sample()
    rng=np.random.default_rng(4)
    c=pd.Series(rng.normal(size=len(x)),index=x.index)
    a=incremental.analyze(x,x,pd.DataFrame({"control":c}))
    assert np.allclose(a.residual_ic,1)

def test_boundary_labels():
    idx=pd.bdate_range("2020-12-20","2021-01-20")
    c=pd.DataFrame({"a":np.arange(len(idx))+100.},index=idx)
    y=labels(c,c,c.notna())
    assert pd.isna(y.loc[(pd.Timestamp("2020-12-31"),"a"),10]) if (pd.Timestamp("2020-12-31"),"a") in y.index else True
    assert y.loc[(pd.Timestamp("2021-01-04"),"a"),1]==pytest.approx(0)

def test_quantiles():
    x=sample()
    a=quantiles(x.rename("x").to_frame(),pd.DataFrame({10:x}))
    assert a.decile.nunique()==10
    assert a.n.sum()==len(x)

def test_forbidden():
    x=sample()
    x.index=pd.MultiIndex.from_arrays([x.index.get_level_values(0)+pd.DateOffset(years=5),x.index.get_level_values(1)],names=["date","ticker"])
    with pytest.raises(ValueError): redundancy.analyze(x.to_frame())

def test_constant_ic_no_warning():
    import warnings
    from research.k_swing.discovery_v26.common import daily_ic
    x=sample()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert daily_ic(x*0,x).isna().all()

def test_constant_redundancy_no_warning():
    import warnings
    x=sample()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a=redundancy.analyze(pd.DataFrame({"constant":x*0,"variable":x}))
    assert pd.isna(a["correlation"].loc["constant","variable"])
    assert a["cluster"].nunique()==2

def test_sparse_bootstrap_no_warning():
    import warnings
    s=pd.Series(np.r_[np.ones(40)*.1,np.full(960,np.nan)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p=predictive.pvalue(s)
    assert 0<p<=1
    rng=np.random.default_rng(20261130)
    starts=rng.integers(0,1000,size=(5000,50))
    idx=(starts[:,:,None]+np.arange(20))%1000
    empty=(idx>=40).all(axis=(1,2)).sum()
    assert p==pytest.approx((1+empty)/5001)

def test_insufficient_bootstrap():
    assert predictive.pvalue(pd.Series(np.ones(39)))==1.
