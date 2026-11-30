import numpy as np
from research.k_swing.discovery_v26.joint_v49 import encode,reconstruct,scores,fit_multi,predict_multi,fit_factor,predict_factor,prevalence,calibration

def test_reconstruct():
    p=reconstruct(np.array([.8]),np.array([.25]),np.array([.75]))
    np.testing.assert_allclose(p,[[.2,.45,.15,.2]])
    np.testing.assert_allclose(scores(p)["U"],[.65])
    np.testing.assert_allclose(scores(p)["D"],[.75])
    np.testing.assert_allclose(scores(p)["E"],[.3])
    np.testing.assert_allclose(encode(np.array([0,1,0,1,np.nan]),np.array([0,0,1,1,0])),[0,1,2,3,np.nan],equal_nan=True)

def test_models():
    rng=np.random.default_rng(49)
    x=rng.normal(size=(104,150,3));e=np.ones(x.shape[:2],bool)
    for both in (False,True):
        z=rng.integers(0,4 if both else 3,size=e.shape).astype(float)
        base=prevalence(x[:100],z[:100],e[:100])
        assert np.isclose(base.sum(),1)
        for fit,predict in ((fit_multi,predict_multi),(fit_factor,predict_factor)):
            m=fit(x[:100],z[:100],e[:100],both)
            p=predict(m,x[100:],e[100:])
            np.testing.assert_allclose(p.sum(-1),1)
            assert np.all(p>=0)
            if not both:assert np.all(p[...,3]==0)
            q=calibration(p,z[100:],e[100:],base,100)
            assert q["days"]==4 and q["joint_brier"]>=0
