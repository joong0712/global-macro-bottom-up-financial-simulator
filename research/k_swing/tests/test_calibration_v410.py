import numpy as np
from research.k_swing.discovery_v26.calibration_v410 import fit_calibrator,apply_calibrator,reliability,top_gap,losses,block_ci

def test_calibrator_structural_zero():
    rng=np.random.default_rng(410)
    z=rng.integers(0,3,size=(110,120)).astype(float)
    e=np.ones(z.shape,bool)
    p=np.broadcast_to([.7,.2,.1,0.],(*z.shape,4)).copy()
    before=losses(p,z,e,100)
    theta,info=fit_calibrator(p,z,e,False,"offset",100)
    assert theta is not None and info["days"]==110
    q=apply_calibrator(p,e,False,theta)
    np.testing.assert_allclose(q.sum(-1),1)
    assert np.all(q[...,3]==0)
    assert losses(q,z,e,100)[:,1].mean()<before[:,1].mean()
    theta,info=fit_calibrator(p[:99],z[:99],e[:99],False,"temperature",100)
    assert theta is None

def test_reliability_and_gap():
    p=np.tile(np.arange(100)/100,(110,1));e=np.ones(p.shape,bool)
    y=(p>.5).astype(float)
    y[:,99]=np.nan
    q=reliability(p,y,e,20)
    assert sum(b["count"] for b in q["bins"])==110*99
    assert np.isclose(sum(b["weight"] for b in q["bins"]),1)
    t=top_gap(p,y,e,20)
    assert t["selected"]==550 and t["observed"]==440
    assert t["actual"]==1 and t["predicted"]<1
    np.testing.assert_allclose(block_ci(np.ones(110)),[1,1])
