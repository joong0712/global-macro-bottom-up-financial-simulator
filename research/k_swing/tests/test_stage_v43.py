import numpy as np
import pandas as pd
from research.k_swing.discovery_v26.stage_v43 import stage_features

def test_stage_prefix():
    rng=np.random.default_rng(43)
    r=pd.DataFrame(rng.normal(.001,.02,(100,4)))
    cl=100*np.exp(r.cumsum());hi=cl*1.01;lo=cl*.99
    q=pd.DataFrame(rng.uniform(1,10,(100,4)))
    args=(r,cl,hi,lo,q)
    a=stage_features(*args);b=stage_features(*(z.iloc[:80] for z in args))
    assert len(a)==12
    for k in a:
        pd.testing.assert_frame_equal(a[k].iloc[:80],b[k])
        assert not np.isinf(a[k].to_numpy()).any()
    assert a["L08"].iloc[:60].isna().all().all()
    assert a["L10"].abs().max().max()<=1+1e-10

def test_breakout_excludes_current_high():
    cl=pd.DataFrame(np.ones((80,1))*100)
    hi=cl.copy();lo=cl*.99;q=cl.copy()
    cl.iloc[-1]=110;hi.iloc[-1]=115
    r=np.log(cl).diff()
    a=stage_features(r,cl,hi,lo,q)
    np.testing.assert_allclose(a["L07"].iloc[-1],np.log(1.1))
    assert a["L05"].iloc[-1].isna().all()
