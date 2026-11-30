import numpy as np
import pandas as pd
from scipy.special import logit
from research.k_swing.discovery_v26.capital_v415 import capital_features,prepare_optional,predict_repair,availability

def test_prefix_and_lagged_capital():
    rng=np.random.default_rng(415)
    cap=pd.DataFrame(rng.uniform(1e8,1e10,(60,150)))
    q=pd.DataFrame(rng.uniform(1e6,1e8,cap.shape))
    r=pd.DataFrame(rng.normal(0,.02,cap.shape));e=cap>0
    a=capital_features(cap,q,r,e)
    short=capital_features(cap.iloc[:45],q.iloc[:45],r.iloc[:45],e.iloc[:45])
    for k in a:pd.testing.assert_frame_equal(a[k].iloc[:45],short[k])
    assert np.isfinite(a["N06"].iloc[-1]).all()
    c=cap.copy();c.iloc[-1]*=2
    b=capital_features(c,q,r,e)
    for k in a:pd.testing.assert_frame_equal(a[k],b[k])
    np.testing.assert_allclose(a["N01"].iloc[-1],np.log(q.iloc[-1]/cap.iloc[-2]))

def test_optional_and_bounded_repair():
    x=np.ones((12,4,2));x[10:,:,0]=np.nan
    train=np.arange(12)<10;e=np.ones(x.shape[:2],bool)
    a,med=prepare_optional(x,train,e)
    assert np.isfinite(a).all() and a.shape==(12,4,4)
    assert np.all(a[10:,:,2]==1)
    np.testing.assert_allclose(availability(x,e),[10/12,1])
    p=np.full(e.shape,.3);q=predict_repair(p,e,a,np.ones(5)*10)
    assert np.max(np.abs(logit(q)-logit(p)))<=.250001
