import numpy as np
import pytest
from research.k_swing.discovery_v26.quantile_v33 import weighted_quantiles, scores_from_quantiles, pinball, fit, predict, calibration, fit_downside, predict_downside

def test_weighted_quantiles():
    np.testing.assert_allclose(weighted_quantiles(np.array([3.,1.,2.]),np.array([1.,8.,1.])),[1.,1.,2.])

def test_crossing_and_scores():
    raw=np.array([[[.2,-.1,.02],[np.nan,np.nan,np.nan]]])
    s,q=scores_from_quantiles(raw)
    np.testing.assert_allclose(q[0,0],[-.1,.02,.2])
    assert s["Q03"][0,0]==pytest.approx(-.03)
    assert s["Q04"][0,0]==pytest.approx(-.3)
    assert all(np.isnan(v[0,1]) for v in s.values())
    np.testing.assert_allclose(pinball(np.array([1.,-1.]),0.,.1),[.1,.9])

def test_fitted_models_and_missingness():
    rng=np.random.default_rng(33)
    x=rng.normal(size=(105,120,3))
    g=.04*x[:,:,0]+(.01+.015*np.abs(x[:,:,1]))*rng.normal(size=(105,120))
    n=g-.006
    e=np.ones(g.shape,dtype=bool)
    m=fit(x[:100],g[:100],n[:100],e[:100])
    s,q,raw=predict(m,x[100:],e[100:])
    assert m["days"]==100 and m["rows"]==12000
    assert (np.diff(q,axis=-1)>=0).all()
    assert np.corrcoef(s["Q02"].ravel(),g[100:].ravel())[0,1]>.6
    c=calibration(m,q,raw,n[100:],e[100:])
    assert c["days"]==5 and 0<=c["interval_coverage"]<=1
    assert c["pinball50"]<c["constant50"]
    down=fit_downside(x[:100],g[:100],n[:100],e[:100])
    d=predict_downside(down,x[100:],e[100:])
    assert ((d>=-1)&(d<=0)).all()
    g[100:]=999;n[100:]=-999
    _,q2,_=predict(m,x[100:],e[100:])
    np.testing.assert_allclose(q,q2)
    x[-1,0,0]=np.nan;e[-1,1]=False
    s,q,_=predict(m,x[-1:],e[-1:])
    assert np.isnan(q[0,:2]).all()
    assert np.isnan(predict_downside(down,x[-1:],e[-1:])[0,:2]).all()
