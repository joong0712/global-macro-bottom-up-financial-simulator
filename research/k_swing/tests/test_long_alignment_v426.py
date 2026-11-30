import numpy as np
import pandas as pd
from research.k_swing.discovery_v26.long_alignment_v426 import filters,filter_first

def test_long_ma_causal():
    n=320
    t=np.arange(n)
    cl=pd.DataFrame({"up":100+t*.03,"down":100-t*.03,"steep":100*1.005**t})
    e=cl.notna()
    a=filters(cl,e);b=filters(cl.iloc[:300],e.iloc[:300])
    for k,v in a.items():pd.testing.assert_frame_equal(v.iloc[:300],b[k])
    assert a["long_compact5"].iloc[-1]["up"]
    assert not a["long_aligned"].iloc[-1]["down"]
    assert not a["long_compact30"].iloc[-1]["steep"]
    assert not a["long_aligned"].iloc[:249].any().any()
    assert not a["long_trend"].iloc[:269].any().any()

def test_filter_first():
    p=np.arange(200,dtype=float)[None,:];q=-p
    e=np.ones(p.shape,bool);mask=p<50
    # Eligible pool 0..49, top20% by high score is 40..49, budget 2.
    assert filter_first(p,q,e,mask)[0].tolist()==[40,41]
    assert len(filter_first(p,q,e,np.zeros_like(e))[0])==0
    mask=p<2
    assert filter_first(p,q,e,mask)[0].tolist()==[1]
