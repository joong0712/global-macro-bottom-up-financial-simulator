import numpy as np
import pytest
from research.k_swing.discovery_v26.net_indicator_v31 import fit,predict,calibration

def fixture():
    rng=np.random.default_rng(31)
    x=rng.normal(size=(120,110,3))
    net=.02+.01*x[:,:,0]
    loss=(x[:,:,1]<0).astype(float)
    return x,net,loss,np.ones(net.shape,dtype=bool)

def test_fit_predict():
    x,n,l,e=fixture()
    model=fit(x,n,l,e)
    s,r=predict(model,x)
    assert model["days"]==120 and model["rows"]==13200
    assert np.corrcoef(s["N01"].ravel(),n.ravel())[0,1]>.99
    assert np.all((r>=0)&(r<=1))
    np.testing.assert_allclose(s["N02"],s["N01"]-.05*r)
    c=calibration(model,s["N01"],r,n,l,e)
    assert c["mae"]<c["constant_mae"] and c["brier"]<c["constant_brier"]

def test_train_only_and_missing():
    x,n,l,e=fixture()
    model=fit(x[:100],n[:100],l[:100],e[:100])
    before=predict(model,x[100:])[0]["N01"].copy()
    n[100:]=1e5;l[100:]=0
    np.testing.assert_allclose(before,predict(model,x[100:])[0]["N01"])
    x[-1,0,0]=np.nan
    assert np.isnan(predict(model,x[-1:])[0]["N01"][0,0])
    with pytest.raises(ValueError,match="Insufficient"):fit(x[:99],n[:99],l[:99],e[:99])
