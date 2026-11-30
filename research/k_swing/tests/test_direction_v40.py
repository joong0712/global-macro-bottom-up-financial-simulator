import numpy as np
from research.k_swing.discovery_v26.direction_v40 import fit_classes,predict_classes,direction_scores,metrics_event,trend_partial,trend_metrics

def test_classifier_and_direction():
    rng=np.random.default_rng(40)
    x=rng.normal(size=(105,110,3));y=np.where(x[:,:,0]>.5,2,np.where(x[:,:,0]<-.5,0,1)).astype(float)
    e=np.ones(y.shape,bool)
    m=fit_classes(x[:100],y[:100],e[:100])
    p=predict_classes(m,x[100:],e[100:])
    np.testing.assert_allclose(p.sum(-1),1)
    s=direction_scores(p)
    assert np.corrcoef(s["D"].ravel(),x[100:,:,0].ravel())[0,1]>.8
    d=metrics_event(s["E"],y[100:],x[100:,:,0],x[100:,:,0]-.006,e[100:],p=p,constant=m["base"])
    assert d["top_up"]>d["base_up"] and d["top_down"]<.1
    assert d["brier"]<d["constant_brier"]
    e[-1,0]=False
    assert np.isnan(predict_classes(m,x[-1:],e[-1:])[0,0]).all()

def test_conditional_trend():
    rng=np.random.default_rng(40)
    x=rng.normal(size=(40,3));y=(x[:,0]>0).astype(float);v=rng.random(40);q=rng.random(40)
    e=np.ones(40,bool)
    assert trend_partial(x,y,v,q,e)[0]>.5
    assert np.isnan(trend_partial(x,y,v,v,e)).all()
    a=np.tile(x[:,0],(101,1));b=np.tile(y,(101,1));ee=np.ones(a.shape,bool)
    m=trend_metrics(1/(1+np.exp(-a)),b,a,a-.01,ee,.5)
    assert m["days"]==101 and m["sufficient"] and m["top_event_rate"]>m["base_rate"]
