import numpy as np
import pandas as pd
from types import SimpleNamespace
from research.k_swing.discovery_v26.gap_odori_v431 import signals,picks_for,simulate
from research.k_swing.pipeline import panel

def test_signal_no_same_day_close(monkeypatch):
    dates=pd.date_range("2026-01-01",periods=7)
    c=pd.DataFrame({"x":[10000,10000,10000,10000,9500,11000,12000]},index=dates)
    o=c.copy();o.iloc[5]=10200
    p=SimpleNamespace(close=c,open=o,traded=c.notna(),factor=c*0+1,base=c.shift(1))
    monkeypatch.setattr(panel,"universe",lambda p,s:c.notna())
    masks,_=signals(p)
    assert masks["cross_all"].iloc[5,0]
    p.close=c.copy();p.close.iloc[5]=9000
    assert signals(p)[0]["cross_all"].iloc[5,0]
    p.open=o.copy();p.open.iloc[5]=9800
    assert not signals(p)[0]["cross_all"].iloc[5,0]

def test_stop_first():
    t=pd.DatetimeIndex(["2026-01-02"])
    a=np.array([[10000.]])
    picks=[np.array([0])]
    x,logs,nav=simulate(t,["005930"],picks,a,a*1.03,a*.97,a,a,a*1e6,.01,.02)
    assert x["ambiguous"]==1 and logs.iloc[0].reason=="stop"
    assert x["net_return_pct"]<0 and x["valid_daily_proxy"]
    x,_,_=simulate(t,["005930"],picks,a,a,a*.7,a*.7,a,a*1e6,.01,.02)
    assert x["invalid_exits"]==1 and not x["valid_daily_proxy"]

def test_budget():
    a=np.ones((1,5),bool)
    assert picks_for(a,np.arange(5.)[None,:])[0].tolist()==[4,3,2]
