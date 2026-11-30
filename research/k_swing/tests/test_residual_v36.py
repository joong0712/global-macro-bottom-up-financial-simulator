import numpy as np
import pandas as pd
import pytest
from research.k_swing.discovery_v26.residual_v36 import features,prior_mask,crossfit,scores,partial_rank

def test_purge_and_crossfit():
    rng=np.random.default_rng(36)
    years=np.repeat([2019,2020,2021,2022],130)
    x=rng.normal(size=(len(years),105,24))
    y=.01*x[:,:,0]+.02*x[:,:,20]+rng.normal(size=x.shape[:2])*.005
    e=np.ones(y.shape,dtype=bool)
    mask=prior_mask(years,2020)
    assert mask.sum()==120 and not mask[120:].any()
    model=crossfit(x,y,e,years,2020)
    assert model["audit"][0]["last_train_index"]==119
    assert model["audit"][0]["first_prediction_index"]==130
    a=scores(model,x[260:],e[260:])
    y[260:]=999
    b=scores(crossfit(x,y,e,years,2020),x[260:],e[260:])
    for k in a:np.testing.assert_allclose(a[k],b[k])
    assert np.mean((a["R02"]-(.01*x[260:,:,0]+.02*x[260:,:,20]))**2)<np.mean((a["B00"]-(.01*x[260:,:,0]+.02*x[260:,:,20]))**2)

def test_prefix_features():
    rng=np.random.default_rng(36)
    d=pd.bdate_range("2023-01-02",periods=80)
    f=lambda a:pd.DataFrame(a,index=d,columns=list("abc"))
    cl=f(100*np.exp(np.cumsum(rng.normal(0,.02,(80,3)),axis=0)))
    op=cl.shift(1)*f(np.exp(rng.normal(0,.01,(80,3))))
    hi=np.maximum(op,cl)*1.01;lo=np.minimum(op,cl)*.99
    q=f(np.exp(rng.normal(20,1,(80,3))))
    ret=np.log(cl).diff();gap=np.log(op/cl.shift(1));intraday=np.log(cl/op)
    shock=np.log(q/q.shift(1).rolling(20,min_periods=20).median())
    args=(op,hi,lo,cl,q,ret,gap,intraday,shock,ret)
    full=features(*args);short=features(*(a.iloc[:60] for a in args))
    assert len(full)==8
    for k in full:pd.testing.assert_frame_equal(full[k].iloc[:60],short[k])

def test_partial():
    rng=np.random.default_rng(36)
    c=rng.normal(size=(300,2));z=rng.normal(size=300)
    assert partial_rank(z,z+.1*c[:,0],c)>.95
    assert np.isnan(partial_rank(z,z,np.column_stack([c[:,0],c[:,0]])))


def test_neutral_gap_is_observed_not_negative_or_missing():
    from research.k_swing.discovery_v26.residual_v36 import conditional_difference
    d=pd.bdate_range("2023-01-02",periods=20)
    g=pd.DataFrame([1.]*5+[-1.]*5+[0.]*10,index=d)
    x=pd.DataFrame([.02]*5+[-.01]*5+[.5]*10,index=d)
    valid=g.notna()&x.notna()
    z=conditional_difference(x,g.gt(0),valid,negative=g.lt(0))
    assert z.iloc[-1,0]==pytest.approx(.03)
    g.iloc[0,0]=np.nan
    z=conditional_difference(x,g.gt(0),g.notna()&x.notna(),negative=g.lt(0))
    assert np.isnan(z.iloc[-1,0])
