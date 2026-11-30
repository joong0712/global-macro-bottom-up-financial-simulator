import numpy as np
import pandas as pd
from research.k_swing.discovery_v26.grid_v422 import grid,compact,stats,join,design
from research.k_swing.discovery_v26.conditions_v421 import matched

def test_grid_causality():
    rng=np.random.default_rng(422)
    cl=pd.DataFrame(100*np.exp(rng.normal(.001,.02,(300,3)).cumsum(0)))
    hi=cl*1.01;lo=cl*.99;v=pd.DataFrame(rng.uniform(1000,10000,cl.shape))
    a={n:z for f,s,c,n,z in grid(cl,hi,lo,v)}
    b={n:z for f,s,c,n,z in grid(*(z.iloc[:270] for z in (cl,hi,lo,v)))}
    assert len(a)==103
    for k,z in a.items():
        pd.testing.assert_frame_equal(z.iloc[:270],b[k])
        assert set(np.unique(z.to_numpy())).issubset({-1,0,1})
    assert a["sma_close:7"].iloc[:250].eq(-1).all().all()
    assert a["cloud_cross:1"].iloc[:78].eq(-1).all().all()

def test_compact_matches_reference():
    rng=np.random.default_rng(422)
    p=rng.uniform(.1,.9,(120,100));top=np.ones(p.shape,bool)
    x=rng.integers(-1,2,p.shape,dtype=np.int8)
    y=rng.integers(0,2,p.shape).astype(float);d=rng.integers(0,2,p.shape).astype(float)
    y[0,:10]=np.nan
    c=compact(p,y,d,top)
    a=stats(x[c["day"],c["col"]],c)
    b=matched(np.where(x<0,np.nan,x),p,y,d,top)
    assert a["matched"]==b["matched"] and a["days"]==b["days"]
    np.testing.assert_allclose(a["delta"],b["delta"])
    z=np.stack([x,np.ones_like(x)],axis=-1)
    np.testing.assert_array_equal(join(z,(0,1)),x)
    assert design(z,[(0,),(0,1)],np.zeros(len(x))).shape==(120,100,12)
