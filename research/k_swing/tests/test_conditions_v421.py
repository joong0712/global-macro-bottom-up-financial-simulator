import numpy as np
import pandas as pd
from research.k_swing.discovery_v26.conditions_v421 import conditions,matched,bins,conjunction,design,passes

def test_causal_rules():
    rng=np.random.default_rng(421)
    cl=pd.DataFrame(100*np.exp(rng.normal(.001,.02,(300,4)).cumsum(0)))
    hi=cl*1.01;lo=cl*.99;v=pd.DataFrame(rng.uniform(1e4,1e5,cl.shape))
    a={n:z for g,n,z in conditions(cl,hi,lo,v)}
    b={n:z for g,n,z in conditions(*(z.iloc[:250] for z in (cl,hi,lo,v)))}
    assert len(a)==46
    for k,z in a.items():
        pd.testing.assert_frame_equal(z.iloc[:250],b[k])
        assert set(np.unique(z.to_numpy()[np.isfinite(z)])).issubset({0,1})
    assert a["cloud_break"].iloc[:78].isna().all().all()
    assert a["close_cross_200"].iloc[:200].isna().all().all()

def test_matched_condition():
    p=np.broadcast_to(np.linspace(.1,.9,100),(120,100))
    top=np.ones(p.shape,bool)
    x=np.broadcast_to(np.arange(100)%2,p.shape).astype(float).copy()
    y=x.copy();d=1-y
    m=matched(x,p,y,d,top,bins(p,top))
    assert m["days"]==120 and m["matched"]==6000
    assert m["delta"]==[1.,-1.,1.,-1.]
    assert passes(m)
    x[0,0]=np.nan
    z=conjunction(x,np.ones_like(x))
    assert np.isnan(z[0,0])
    a=design(np.stack([x,np.ones_like(x)],axis=-1),[(0,),(0,1)])
    assert a.shape==(120,100,4) and a[0,0].tolist()==[0,1,0,1]
