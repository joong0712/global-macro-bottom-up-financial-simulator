import pandas as pd
import pytest
from research.k_swing.tests.test_causal_backtest_v26 import fixture
from research.k_swing.discovery_v26.stop_backtest_v34 import run
from research.k_swing.discovery_v26.causal_backtest import run as original
from research.k_swing.pipeline.config import PRIMARY

def go(p,e,a,stop,last=4,runner=run):
    d=p.sessions
    kwargs={} if runner is original else {"stop":stop}
    return runner(p,{d[0]:["000010"]},2,str(d[0].date()),str(d[last-2].date()),e,a,
                  PRIMARY.with_(top_n=1,zero_cost=True),data_end=d[last],**kwargs)

def test_no_stop_identity():
    p,e,a=fixture()
    a1=go(p,e,a,None);a2=go(p,e,a,None,runner=original)
    pd.testing.assert_frame_equal(a1.daily,a2.daily)
    pd.testing.assert_frame_equal(a1.trades,a2.trades)

def test_entry_day_touch():
    p,e,a=fixture()
    p.low.iloc[1]=96
    r=go(p,e,a,.03)
    assert r.trades.iloc[0].gross_return==pytest.approx(-.03)
    assert r.trades.iloc[0].sessions_held==1

def test_gap():
    p,e,a=fixture()
    p.open.iloc[2]=90;p.low.iloc[2]=89;p.close.iloc[2]=91
    r=go(p,e,a,.03)
    assert r.trades.iloc[0].gross_return==pytest.approx(-.1)
    assert r.counters["stop_gap"]==1 and r.counters["stop_beyond_threshold"]==1

def test_locked_deferral():
    p,e,a=fixture()
    p.open.iloc[2]=70;p.low.iloc[2]=70;p.close.iloc[2]=70
    p.open.iloc[3]=80;p.low.iloc[3]=79;p.close.iloc[3]=81
    r=go(p,e,a,.05)
    assert r.trades.iloc[0].exit_date==p.sessions[3]
    assert r.trades.iloc[0].gross_return==pytest.approx(-.2)
    assert r.counters["stop_deferred"]==1

def test_unresolved_locked_stop():
    p,e,a=fixture()
    for k in ("open","low","close"):getattr(p,k).iloc[2:5]=70
    r=go(p,e,a,.03)
    assert r.trades.empty and r.counters["unresolved_positions"]==1
    assert r.counters["terminal_cash_only_nav"]==pytest.approx(.5)
