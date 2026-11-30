import numpy as np
import pandas as pd
from research.k_swing.discovery_v26.compact_uptrend_v425 import filters,select,audit

def test_trend_causal():
    n=150
    cl=pd.DataFrame({"up":100+np.arange(n)*.05,"down":100-np.arange(n)*.05,"steep":100*1.01**np.arange(n)})
    e=cl.notna()
    a=filters(cl,e);b=filters(cl.iloc[:140],e.iloc[:140])
    for k,v in a.items():pd.testing.assert_frame_equal(v.iloc[:140],b[k])
    assert a["compact5_long"].iloc[-1]["up"]
    assert not a["aligned"].iloc[-1]["down"]
    assert not a["compact8"].iloc[-1]["steep"]
    assert not a["compact5_long"].iloc[:129].any().any()

def test_budget():
    s=np.arange(200,dtype=float)[None,:];e=np.ones(s.shape,bool)
    top=s>=160;mask=s<198
    a=select(s,e,top,mask,"veto");b=select(s,e,top,mask,"refill")
    assert len(a[0])==0 and b[0].tolist()==[197,196]
    y=np.zeros_like(s);d=np.ones_like(s)
    q,_=audit(b,y,d)
    assert q["selected"]==2 and q["rates"][3]==1
