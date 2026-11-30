import numpy as np
from research.k_swing.discovery_v26.probability_v46 import paths,labels,selected_indices,describe,map_grid,gate_probability

def test_price_events():
    cl=np.full((30,2),100.);op=cl.copy();hi=cl.copy();lo=cl.copy()
    hi[1,0]=110;lo[2,0]=90
    years=np.full(30,2020);e=np.ones(cl.shape,bool)
    p=paths(cl,op,hi,lo,e,years,5)
    u,d=labels(p,"touch",.10)
    assert u[0,0]==1 and d[0,0]==1
    assert labels(p,"close",.10)[0][0,0]==0
    assert np.isnan(u[-5:]).all()
    years[3:]=2021
    assert np.isnan(paths(cl,op,hi,lo,e,years,5)["high"][0]).all()

def test_signal_selection_censoring():
    s=np.arange(100,dtype=float)[None,:];e=np.ones(s.shape,bool)
    y=np.zeros(s.shape);y[0,95:]=np.nan
    d=y.copy()
    z=describe(s,y,d,e,100,fractions=(.05,),auc=False)["top"]["0.05"]
    assert z["selected"]==5 and z["observed"]==0
    assert selected_indices(np.ones(100),e[0],.05).size==0
    y[:]=np.nan;d[:]=np.nan
    z=describe(s,y,d,e,100,fractions=(.05,),auc=False)["top"]["0.05"]
    assert z["selected"]==5 and z["observed"]==0

def test_map_and_gate():
    s=np.arange(100,dtype=float)[None,:,None];e=np.ones(s.shape[:2],bool)
    p={"close":np.zeros(e.shape),"high":np.zeros(e.shape),"low":np.zeros(e.shape)}
    p["close"][0,95:]=.1;p["high"][0,95:]=.1
    rows=map_grid(s,p,e,["x"])
    z=next(r for r in rows if r["kind"]=="close" and r["threshold"]==.1)
    assert len(rows)==12 and z["events"]==5
    assert z["features"]["x"]["top"]["precision"]==.5
    good={"top":{"0.05":{"days":100,"selected":1100,"observed":1050,"coverage":.955,
        "lift":2.,"delta":.05,"down":.2,"base_down":.1,"p":.001}}}
    assert gate_probability(good,8,True) is None
    good["top"]["0.05"]["lift"]=1.1
    assert gate_probability(good,8,True)=="WEAK_LIFT"
