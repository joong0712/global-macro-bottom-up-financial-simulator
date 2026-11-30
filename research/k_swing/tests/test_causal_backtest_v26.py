import numpy as np
import pandas as pd
import pytest
from research.k_swing.pipeline.panel import Panel
from research.k_swing.pipeline.config import PRIMARY
from research.k_swing.discovery_v26.causal_backtest import run

def fixture():
    d=pd.bdate_range("2020-01-02",periods=7)
    x=pd.DataFrame(100.,index=d,columns=["000010"])
    vol=x.copy()
    amt=x*1e8
    p=Panel(open=x.copy(),high=x.copy(),low=x.copy(),close=x.copy(),base=x.copy(),
        volume=vol,amount=amt,eligible_static=x.notna(),factor=x/100,
        adj_open=x.copy(),adj_high=x.copy(),adj_low=x.copy(),adj_close=x.copy())
    return p,x.notna(),amt

def evaluate(p,e,a,last=4):
    d=p.sessions
    return run(p,{d[0]:["000010"]},2,str(d[0].date()),str(d[last-2].date()),e,a,
               PRIMARY.with_(top_n=1,zero_cost=True),data_end=d[last])

def test_halted_position_not_cash():
    p,e,a=fixture()
    p.volume.iloc[2:5]=0
    p.close.iloc[2:5]=np.nan
    r=evaluate(p,e,a)
    assert r.trades.empty
    assert r.counters["unresolved_positions"]==1
    assert r.counters["terminal_cash_only_nav"]==pytest.approx(.5)
    assert r.counters["terminal_marked_nav"]==pytest.approx(1.)

def test_delayed_sale_only_on_tradable_day():
    p,e,a=fixture()
    p.volume.iloc[2]=0
    r=evaluate(p,e,a)
    assert len(r.trades)==1
    assert r.trades.iloc[0].exit_date==p.sessions[3]
    assert r.counters["delayed_exit"]==1
    assert r.counters["terminal_cash_only_nav"]==pytest.approx(1.)

def test_future_disappearance_does_not_change_prefix():
    p,e,a=fixture()
    baseline=evaluate(p,e,a)
    p.close.iloc[5:]=np.nan
    p.volume.iloc[5:]=0
    p.factor.iloc[5:]=.5
    changed=evaluate(p,e,a)
    pd.testing.assert_frame_equal(baseline.daily,changed.daily)
    pd.testing.assert_frame_equal(baseline.trades,changed.trades)

def test_limit_up_and_invalid_block():
    p,e,a=fixture()
    p.open.iloc[1]=130
    r=evaluate(p,e,a)
    assert r.counters["blocked_entry"]==1 and r.trades.empty
    with pytest.raises(ValueError,match="research block"):
        run(p,{},2,"2020-01-02","2021-01-01",e,a,PRIMARY,data_end=pd.Timestamp("2021-01-05"))


def test_exact_roundtrip_costs_and_cash_conservation():
    from research.k_swing.pipeline import config
    p,e,a=fixture()
    d=p.sessions
    result=run(p,{d[0]:["000010"]},2,str(d[0].date()),str(d[0].date()),e,a,
               PRIMARY.with_(top_n=1),data_end=d[2])
    slip=config.slippage(a.iloc[0,0])
    fee=config.COMMISSION
    tax=config.sell_tax(d[2])
    expected=(1-slip)*(1-fee-tax)/((1+slip)*(1+fee))
    assert result.trades.iloc[0].net_return==pytest.approx(expected-1)
    assert result.counters["terminal_cash_only_nav"]==pytest.approx(.5+.5*expected)
    np.testing.assert_allclose(result.daily.marked_nav,result.daily.cash+result.daily.invested*result.daily.marked_nav)

def test_split_does_not_create_phantom_loss():
    p,e,a=fixture()
    for name in ("open","high","low","close","base"):
        getattr(p,name).iloc[2:]=50.
    p.factor.iloc[2]=.5
    result=evaluate(p,e,a)
    assert result.trades.iloc[0].gross_return==pytest.approx(0)
    assert result.counters["terminal_cash_only_nav"]==pytest.approx(1.)

def test_limit_down_exit_is_delayed():
    p,e,a=fixture()
    p.close.iloc[2]=70.
    result=evaluate(p,e,a)
    assert result.trades.iloc[0].exit_date==p.sessions[3]
    assert result.counters["delayed_exit"]==1

def test_unresolved_sleeve_cannot_reuse_invested_capital():
    p,e,a=fixture()
    d=p.sessions
    p.volume.iloc[2]=0.
    result=run(p,{d[0]:["000010"],d[2]:["000010"]},2,str(d[0].date()),str(d[2].date()),e,a,
               PRIMARY.with_(top_n=1,zero_cost=True),data_end=d[4])
    assert result.counters["filled"]==1
    assert result.counters["blocked_entry"]==1
    assert result.daily.cash.ge(0).all()
    assert result.counters["terminal_cash_only_nav"]==pytest.approx(1.)
