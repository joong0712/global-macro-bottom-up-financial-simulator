import numpy as np
from scipy.special import logit
from research.k_swing.discovery_v26.pattern_v413 import fit_medians,features,fit_centroids,assign,fit_experts,predict_experts,blend,select_weight,apply_high

def test_optional_missing_and_bound():
    rng=np.random.default_rng(413)
    x=rng.normal(size=(110,120,20)).astype(np.float32)
    w=rng.normal(size=(110,120,3)).astype(np.float32)
    e=np.ones(x.shape[:2],bool)
    w[::2,:,0]=np.nan
    med=fit_medians(w[:100],e[:100])
    a=features(x,w,med)
    assert a.shape==(*e.shape,26) and np.isfinite(a).all()
    assert np.all(a[::2,:,23]==1) and np.all(a[1::2,:,23]==0)
    p=np.full(e.shape,.2);q=np.full(e.shape,.9)
    b=blend(p,q,e,.5)
    np.testing.assert_allclose(logit(b)-logit(p),.25)
    np.testing.assert_allclose(blend(p,q,e,0),p)
    hi=e.copy();hi[:,10:]=False
    h=apply_high(p,a[...,20:],e,hi,np.array([10.,1.,1.,1.,1.,1.,1.]))
    np.testing.assert_allclose(h[~hi],p[~hi])
    assert np.max(np.abs(logit(h[hi])-logit(p[hi])))<=.1250001

def test_frozen_centroids_and_experts():
    rng=np.random.default_rng(414)
    x=rng.normal(size=(112,160,26)).astype(np.float32)
    e=np.ones(x.shape[:2],bool);y=(rng.random(e.shape)<.35).astype(float)
    c,a=fit_centroids(x[:105],y[:105],e[:105])
    assert c.shape==(4,23) and a["days"]==105
    g=assign(x,e,c)
    np.testing.assert_array_equal(g[:105],assign(x[:105],e[:105],c))
    direct,experts,fallback=fit_experts(x[:105],y[:105],e[:105],g[:105],4)
    p=predict_experts(direct,experts,x[105:],e[105:],g[105:])
    assert np.isfinite(p).all() and np.all((p>0)&(p<1))
    assert len(experts)+len(fallback)==4

def test_weight_insufficient_dates():
    p=np.tile(np.linspace(.1,.9,100),(30,1));y=(p>.8).astype(float);e=np.ones(p.shape,bool)
    w,rows=select_weight(p,p,y,1-y,e,100)
    assert w==0 and len(rows)==4
