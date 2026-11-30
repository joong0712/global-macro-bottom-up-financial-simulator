import numpy as np
import pytest
from research.k_swing.discovery_v26.barrier_v35 import labels
from research.k_swing.discovery_v26.path_model_v35 import fit,predict
from research.k_swing.discovery_v26.barrier_backtest_v35 import run
from research.k_swing.tests.test_causal_backtest_v26 import fixture
from research.k_swing.pipeline.config import PRIMARY

def lab():
    op=np.full((12,1),100.)
    hi=op.copy();lo=op.copy();cl=op.copy()
    base=op.copy();vol=op.copy()
    e=np.ones(op.shape,dtype=bool);years=np.full(12,2020)
    slip=np.zeros_like(op);tax=np.zeros(12)
    return op,hi,lo,cl,base,vol,e,years,slip,tax

def calc(a):
    o,h,l,c,b,v,e,y,s,t=a
    return labels(o,h,l,c,o,c,b,v,e,y,s,t,commission=0)

def test_order_and_ambiguity():
    a=lab();a[1][1]=106;a[2][1]=96
    y,_,counts=calc(a)
    np.testing.assert_allclose(y[0,0],[0,.06,.04,-.03,11])
    assert counts["ambiguity"]==1
    a[0][2]=106;a[1][2]=107;a[2][2]=96
    y,_,_=calc(a)
    assert y[0,0,0]==0 # entry-day stop happened first
    a[2][1]=99;a[1][1]=101
    y,_,_=calc(a)
    assert y[0,0,0]==1 and y[0,0,4]==2
    assert y[0,0,3]==pytest.approx(.05)

def test_gap_and_censor():
    a=lab()
    a[0][2]=90;a[2][2]=89
    y,_,_=calc(a)
    assert y[0,0,3]==pytest.approx(-.1)
    a[5][5]=0
    assert np.isnan(calc(a)[0][0,0]).all()
    a=lab();a[7][5:]=2021
    assert np.isnan(calc(a)[0][0,0]).all()

def test_portfolio_ambiguous():
    p,e,a=fixture();d=p.sessions
    p.low.iloc[1]=96;p.high.iloc[1]=106
    r=run(p,{d[0]:["000010"]},2,str(d[0].date()),str(d[0].date()),e,a,
          PRIMARY.with_(top_n=1,zero_cost=True),data_end=d[2],stop=.03)
    assert r.trades.iloc[0].gross_return==pytest.approx(-.03)
    assert r.counters["ambiguous_bars"]==1

@pytest.mark.parametrize("method",["linear","tree"])
def test_models(method):
    rng=np.random.default_rng(35);x=rng.normal(size=(105,110,3))
    p=(x[:,:,0]>0).astype(float)
    y=np.stack([p,np.abs(x[:,:,0])*.02,np.abs(x[:,:,1])*.03,x[:,:,0]*.02,11-8*p],axis=-1)
    e=np.ones(p.shape,dtype=bool)
    m=fit(x[:100],y[:100],e[:100],method)
    s,pred=predict(m,x[100:],e[100:])
    assert len(s)==6 and np.all((pred[...,0]>=0)&(pred[...,0]<=1))
    assert np.corrcoef(s["A01"].ravel(),p[100:].ravel())[0,1]>.5
    y[100:]=999
    _,again=predict(m,x[100:],e[100:])
    np.testing.assert_allclose(pred,again)
    e[-1,0]=False
    assert np.isnan(predict(m,x[-1:],e[-1:])[1][0,0]).all()
