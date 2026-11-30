import numpy as np
import pandas as pd
from research.k_swing.discovery_v26.dante_v428 import patterns,standalone

def test_prefix_causality_and_missing():
    rng=np.random.default_rng(428)
    c=pd.DataFrame(100*np.exp(np.cumsum(rng.normal(0,.02,(800,4)),axis=0)))
    o=c.shift(1).fillna(c);h=np.maximum(o,c)*1.01;l=np.minimum(o,c)*.99
    v=pd.DataFrame(rng.lognormal(10,1,c.shape))
    args=(c,o,h,l,v)
    a=patterns(*args);b=patterns(*(x.iloc[:780] for x in args))
    assert len(a)==25
    for k,x in a.items():pd.testing.assert_frame_equal(x.iloc[:780],b[k])
    v.iloc[-1]=0
    assert not any(x.iloc[-1].any() for x in patterns(c,o,h,l,v).values())

def test_budget():
    p=np.arange(200,dtype=float)[None,:];e=np.ones_like(p,bool)
    mask=p<50
    assert standalone(p,p,e,mask)[0].tolist()==[49,48]
    assert len(standalone(p,p,e,np.zeros_like(e))[0])==0
