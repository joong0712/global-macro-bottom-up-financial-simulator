import numpy as np
from research.k_swing.discovery_v26.onset_v42 import rank_changes,cohorts,phase_audit

def test_changes_prefix_and_missing():
    rng=np.random.default_rng(42)
    names=["shock","range","G02","G03","F07","D04"]
    x=rng.normal(size=(40,3,6));x[3,0,0]=np.nan
    a,n=rank_changes(x,names)
    b,_=rank_changes(x[:25],names)
    np.testing.assert_allclose(a[:25],b,equal_nan=True)
    assert len(n)==12
    assert np.isnan(a[:3]).all() and np.isnan(a[6,0,0])
    np.testing.assert_allclose(a[15,:,1],x[15,:,0]-x[5,:,0],rtol=1e-6)

def test_cohort_partition():
    a=np.array([np.log(.94),np.log(.95),0.,np.log(1.05),np.log(1.06),np.nan])
    g=cohorts(a)
    np.testing.assert_array_equal(g["quiet"],[0,1,1,1,0,0])
    np.testing.assert_array_equal(sum(m.astype(int) for m in g.values()),np.isfinite(a))

def test_phase_counts():
    y=np.tile([0.,1.,np.nan],(30,1));e=np.ones(y.shape,bool);e[2,1]=False
    for h in (5,20):
        rows=phase_audit(y,e,h)
        assert len(rows)==h and sum(r["rows"] for r in rows)==59
        assert sum(r["events"] for r in rows)==29
