import numpy as np
import pandas as pd
from research.k_swing.discovery_v26.execution_v424 import simulate

def test_stop_first():
    d=pd.bdate_range("2026-01-02",periods=6);shape=(6,1)
    o=np.full(shape,10000.);h=o.copy();l=o.copy();c=o.copy()
    h[1]=10600;l[1]=9600
    picks=[np.array([0])]+[np.array([],int)]*5
    s,n,t=simulate(d,["000010"],picks,o,h,l,c,o,c,o,np.full(shape,10e9),"next_open",.05)
    assert s["closed"]==1 and s["counters"]["ambiguous"]==1
    assert t.iloc[0].reason=="stop" and t.iloc[0].entry_date==str(d[1].date())
    assert s["net_return_pct"]<0 and s["costs_krw"]>0

def test_confirmation_and_gap():
    d=pd.bdate_range("2026-01-02",periods=7);shape=(7,1)
    o=np.full(shape,10000.);h=o.copy();l=o.copy();c=o.copy()
    c[1]=10100;h[1]=10100;o[2]=10200;h[2]=10200;c[2]=10200
    picks=[np.array([0])]+[np.array([],int)]*6
    s,n,t=simulate(d,["000010"],picks,o,h,l,c,o,c,np.full(shape,10000.),np.full(shape,10e9),"confirmed_open",.05)
    assert s["closed"]==1 and t.iloc[0].entry_date==str(d[2].date())
    o[2]=10600;h[2]=10600
    s,n,t=simulate(d,["000010"],picks,o,h,l,c,o,c,np.full(shape,10000.),np.full(shape,10e9),"confirmed_open",.05)
    assert s["counters"]["gap_skip"]==1 and s["closed"]==0
