import numpy as np
import pytest
from research.k_swing.discovery_v26.distribution_v32 import targets,training_rows,fit,predict,calibration

def fixture():
    rng=np.random.default_rng(32)
    x=rng.normal(size=(105,120,4))
    gross=.05*x[:,:,0]+.01*rng.normal(size=(105,120))
    net=gross-.006
    e=np.ones(gross.shape,dtype=bool)
    e[:50,:10]=False
    return x,gross,net,e

def test_targets():
    c,p,n=targets(np.array([-.05,-.049,.049,.05]),np.array([-.07,-.02,.01,.03]))
    np.testing.assert_array_equal(c,[0,1,1,2])
    np.testing.assert_allclose(p,[0,0,.01,.03])
    np.testing.assert_allclose(n,[.07,.02,0,0])

def test_weights():
    x,g,n,e=fixture()
    a,b,c,w,d=training_rows(x,g,n,e)
    assert d==105 and len(w)==e.sum()
    np.testing.assert_allclose(w[:110].sum(),w[-120:].sum())
    assert w.mean()==pytest.approx(1.)
    with pytest.raises(ValueError,match="Insufficient"):training_rows(x[:99],g[:99],n[:99],e[:99])

@pytest.mark.parametrize("method",["linear","tree"])
def test_model(method):
    x,g,n,e=fixture()
    m=fit(x[:100],g[:100],n[:100],e[:100],method)
    s,p=predict(m,x[100:],e[100:])
    assert set(s)=={"N04","N05","N06","N07","N10"}
    np.testing.assert_allclose(p.sum(axis=-1),1,atol=1e-6)
    assert (p>=0).all() and (p<=1).all()
    assert np.corrcoef(s["N04"].ravel(),g[100:].ravel())[0,1]>.5
    np.testing.assert_allclose(s["N06"],np.log((p[...,2]+.05)/(p[...,0]+.05)))
    c=calibration(m,p,s["N10"],g[100:],n[100:],e[100:])
    assert c["brier"]<c["constant_brier"] and c["mae"]<c["constant_mae"]
    assert len(c["bins"])==30
    assert sum(b["count"] for b in c["bins"])==3*5*120
    g[100:]=999;n[100:]=-999
    after,_=predict(m,x[100:],e[100:])
    np.testing.assert_allclose(s["N10"],after["N10"])
    x[-1,0,0]=np.nan
    e[-1,1]=False
    s,p=predict(m,x[-1:],e[-1:])
    assert np.isnan(p[0,:2]).all()
    assert all(np.isnan(v[0,:2]).all() for v in s.values())
