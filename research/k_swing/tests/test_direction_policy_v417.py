import numpy as np
from scipy.special import logit
from research.k_swing.discovery_v26.direction_policy_v417 import exclusive_target,rank_score,daily_events,policy_search,rule_direction

def test_exclusive_and_rank():
    y=np.array([[0.,1.,0.,1.,np.nan]]);d=np.array([[0.,0.,1.,1.,0.]])
    np.testing.assert_allclose(exclusive_target(y,d),[[np.nan,1,0,np.nan,np.nan]],equal_nan=True)
    p=np.array([[.1,.3,.5,.7,.9]]);e=np.ones(p.shape,bool)
    s=rank_score(p,np.array([[4.,-4.,0.,.5,1.]]),e,.25)
    assert np.max(np.abs(s-logit(p)))<=.250001
    arr,counts=daily_events(s,y,d,e,1,.8)
    assert counts["selected"]==4 and counts["observed"]==3
    assert sum(counts[k] for k in ("up_only","down_only","both","neither"))==3
    assert np.isclose(arr[0,0],arr[0,2]+arr[0,4])

def test_policy_fixed_budget():
    rng=np.random.default_rng(417)
    x=rng.uniform(-.5,.5,(45,100,3));p=rng.uniform(.15,.5,(45,100));e=np.ones(p.shape,bool)
    y=(x[...,0]>0).astype(float);d=1-y
    for learn in (True,False):
        rule,info=policy_search(x,p,y,d,e,["a","b","c"],20,learn=learn,episodes=12)
        assert rule is not None and rule[0]//2!=rule[1]//2
        assert info["episodes"]==12 and len(info["trials"])==12
        assert info["unique"]<=12
        assert np.isfinite(rank_score(p,rule_direction(rule,x),e,rule[2])).all()
        if not learn:np.testing.assert_allclose(info["first_policy"],np.ones(6)/6)
