import numpy as np
from scipy.special import logit
from research.k_swing.discovery_v26.regime_v414 import fit_context,context,context_features,select_regime_weights,apply_regime,fit_market_offset,apply_market_offset
from research.k_swing.discovery_v26.pattern_v413 import blend
from research.k_swing.discovery_v26.specialists_v412 import swaps

def test_context_and_regime():
    rng=np.random.default_rng(414)
    raw=rng.normal(size=(120,3));raw[-1,0]=np.nan;train=np.arange(120)<100
    mu,sd,cut=fit_context(raw,train);c,g=context(raw,mu,sd,cut)
    np.testing.assert_allclose(mu,np.median(raw[:100],axis=0))
    assert g[-1]==-1 and c[-1,0]==0 and c[-1,3]==1
    x=np.ones((120,5,26),np.float32)
    assert context_features(x,c,2,21).shape==(120,5,38)
    p=np.full((120,5),.3);q=np.full(p.shape,.9);e=np.ones(p.shape,bool)
    a=apply_regime(p,q,e,g,.1,{0:.5})
    np.testing.assert_allclose(a[g==0],blend(p[g==0],q[g==0],e[g==0],.5))
    np.testing.assert_allclose(a[-1],blend(p[-1:],q[-1:],e[-1:],.1)[0])

def test_offset_preserves_ranking():
    rng=np.random.default_rng(415)
    p=rng.uniform(.1,.8,(120,150));e=np.ones(p.shape,bool);c=rng.normal(size=(120,6))
    y=(rng.random(p.shape)<p).astype(float);d=1-y
    beta,info=fit_market_offset(p,y,e,c,100)
    assert beta is not None
    q=apply_market_offset(p,e,c,beta)
    assert np.max(np.abs(logit(q)-logit(p)))<=.25000001
    assert swaps(p,q,y,d,e,100)["added"]==0
    glob,w,audit=select_regime_weights(p,p,y,d,e,np.zeros(120,int),100)
    assert glob==0 and all(v==0 for v in w.values())
