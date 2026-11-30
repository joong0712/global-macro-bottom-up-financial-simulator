import numpy as np
import pandas as pd
import pytest
from research.k_swing.discovery_v26.dante_only_v429 import picks_for, DAY_ONLY
from research.k_swing.discovery_v26.dante_intraday_v429 import prepare,simulate

def test_pure_pick():
    a=np.ones((1,5),bool)
    assert picks_for(a,a,np.arange(5.)[None,:])[0].tolist()==[4,3,2]
    assert "odori" in DAY_ONLY

def sample():
    t=pd.date_range("2026-01-02 09:00",periods=78,freq="5min")
    z=np.full(len(t),10000.)
    return pd.DataFrame(dict(timestamp=t,code="005930",open=z,high=z,low=z,close=z,volume=100,prev_close=z,prev_sma5=z,prev_turnover20=1e10))

def test_intraday_guards():
    a=sample()
    assert len(prepare(a))==78
    with pytest.raises(ValueError):prepare(a.iloc[:-1])
    with pytest.raises(ValueError):prepare(pd.concat([a,a]))
    q=simulate(a,"odori",.01,.02)
    assert q["closed"]==0 and q["net_return_pct"]==0
    with pytest.raises(ValueError):simulate(a.drop(columns="prev_sma5"),"gap_odori",.01,.02)

def test_prefix():
    a=sample()
    b=sample();b["timestamp"]+=pd.Timedelta(days=3)
    b["close"]=b["open"]=b["high"]=b["low"]=11000.
    x=prepare(a);y=prepare(pd.concat([a,b]))
    pd.testing.assert_frame_equal(x,y.iloc[:len(x)].reset_index(drop=True))
