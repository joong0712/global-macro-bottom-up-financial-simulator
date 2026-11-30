import numpy as np
import pandas as pd
import pytest
from research.k_swing.discovery_v26.followup_v26 import association,residual,regimes,contrast

def test_association():
    x=np.arange(200,dtype=float)
    p,s,m,n=association(x,-x)
    assert p==pytest.approx(-1) and s==pytest.approx(-1)
    assert m==pytest.approx(np.log(10)) and n==200
    assert np.isnan(association(x,np.ones(200))[1])
    x[:110]=np.nan
    assert np.isnan(association(x,-x)[0])

def test_residual_full_rank():
    rng=np.random.default_rng(26)
    z=rng.normal(size=(1000,3))
    x=z[:,0]+rng.normal(size=1000)
    y=x+z[:,1]+rng.normal(size=1000)
    raw,r,n,status=residual(x,y,z)
    assert status=="valid" and n==1000 and r>0
    assert residual(x,y,np.column_stack([z,z[:,0]]))[-1]=="rank_deficient"
    assert residual(x[:90],y[:90],z[:90])[-1]=="insufficient"

def test_regime_prefix_invariant():
    rng=np.random.default_rng(26)
    m=pd.Series(rng.normal(0,.01,600),index=pd.bdate_range("2019-01-01",periods=600))
    pd.testing.assert_frame_equal(regimes(m).iloc[:400],regimes(m.iloc[:400]))
    assert regimes(m).iloc[0].tolist()==["unknown","unknown"]

def test_rank_contrast():
    x=np.arange(200,dtype=float)
    y=(x-100)/1000
    assert contrast(x,y)>0
    assert contrast(-x,y)<0
    assert np.isnan(contrast(x,np.zeros(200)))
