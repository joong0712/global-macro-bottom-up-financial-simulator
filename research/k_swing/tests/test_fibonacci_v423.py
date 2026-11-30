import numpy as np
import pandas as pd
from research.k_swing.discovery_v26.fibonacci_v423 import anchors,fib_grid,FIB_VALUES

def test_anchor_windows():
    hi=pd.DataFrame({"x":np.arange(1,151,dtype=float)+2})
    lo=hi-2
    a,b,c=anchors(hi,lo,10)
    assert a.iloc[50,0]==31 and b.iloc[50,0]==52 and c is None
    a,b,c=anchors(hi,lo,10,True)
    assert a.iloc[50,0]==21 and b.iloc[50,0]==42 and c.iloc[50,0]==41

def test_grid_prefix_causality():
    rng=np.random.default_rng(423)
    cl=pd.DataFrame(100*np.exp(rng.normal(.001,.02,(220,3)).cumsum(0)))
    hi=cl*1.01;lo=cl*.99
    a={n:z for f,s,c,n,z in fib_grid(cl,hi,lo)}
    b={n:z for f,s,c,n,z in fib_grid(cl.iloc[:200],hi.iloc[:200],lo.iloc[:200])}
    assert len(a)==96
    assert sum(k.startswith("fib_") for k in a)==48
    for k,z in a.items():
        pd.testing.assert_frame_equal(z.iloc[:200],b[k])
        assert set(np.unique(z.to_numpy())).issubset({-1,0,1})
    assert a["fib_extension3:2:1"].iloc[:120].eq(-1).all().all()
    assert a["fib_rebound:0:1"].iloc[:20].eq(-1).all().all()

def test_reclaim_uses_fixed_prior_levels():
    cl=pd.DataFrame({"x":[100.]*10+[120.]*9+[108.,113.]})
    hi=cl.copy();lo=cl.copy()
    z={n:a for f,s,c,n,a in fib_grid(cl,hi,lo)}
    # A=100, B=120, .5 retracement=110. Previous close 108, now 113.
    assert z["fib_reclaim:0:2"].iloc[20,0]==1
    cl.iloc[20,0]=109
    z={n:a for f,s,c,n,a in fib_grid(cl,hi,lo)}
    assert z["fib_reclaim:0:2"].iloc[20,0]==0
