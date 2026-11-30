import numpy as np
import pandas as pd
from types import SimpleNamespace
from research.k_swing.pipeline import panel
from research.k_swing.discovery_v26.daytrade_v432 import masks,select,simulate

def test_causal(monkeypatch):
    idx=pd.date_range("2026-01-01",periods=45)
    c=pd.DataFrame({"x":np.r_[np.full(43,10000.),9500.,11000.]},index=idx)
    o=c.copy();o.iloc[-1]=10200
    p=SimpleNamespace(close=c,open=o,high=c*1.01,low=c*.99,traded=c.notna(),factor=c*0+1,base=c.shift(1),volume=c*0+100)
    monkeypatch.setattr(panel,"universe",lambda p,s:c.notna())
    a,_=masks(p);assert a["odori_all"].iloc[-1,0]
    p.close=c.copy();p.close.iloc[-1]=8000;p.high=p.high.copy();p.high.iloc[-1]=20000;p.volume=p.volume.copy();p.volume.iloc[-1]=999999
    b,_=masks(p)
    for k in a:pd.testing.assert_frame_equal(a[k],b[k])

def test_order_and_daily():
    t=pd.DatetimeIndex(["2026-01-02"])
    a=np.array([[10000.]])
    picks=[np.array([0])]
    x,_,_=simulate(t,["005930"],picks,a,a*1.05,a*.98,a,a,a*1e6,.01,.03,slots=1)
    y,_,_=simulate(t,["005930"],picks,a,a*1.05,a*.98,a,a,a*1e6,.01,.03,slots=1,order="target_first")
    assert x["ambiguous"]==y["ambiguous"]==1
    assert x["net_return_pct"]<0<y["net_return_pct"]
    assert y["goal3_days"]==0 and y["active_days"]==1
    assert select(np.ones((1,5),bool),np.arange(5.)[None,:],1)[0].tolist()==[4]
