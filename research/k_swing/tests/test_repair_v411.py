import numpy as np
import pandas as pd
from research.k_swing.discovery_v26.repair_v411 import weak_features,diagnose,choose,fit_offset,apply_offset,daily_brier

def test_causal_features():
    rng=np.random.default_rng(411)
    ret=pd.DataFrame(rng.normal(0,.02,(90,8)))
    cl=100*np.exp(ret.cumsum());op=cl.shift(1)*np.exp(ret*.2)
    hi=np.maximum(op,cl)*1.01;lo=np.minimum(op,cl)*.99
    q=pd.DataFrame(rng.uniform(1,10,ret.shape));market=ret.mean(1);shock=np.log(q/q.shift(1))
    args=(ret,op,cl,hi,lo,q,market,shock)
    full=weak_features(*args);prefix=weak_features(*(a.iloc[:70] for a in args))
    assert len(full)==8
    for k in full:
        pd.testing.assert_frame_equal(full[k].iloc[:70],prefix[k])
        assert np.isfinite(full[k].iloc[-1]).any()

def test_residual_and_offset():
    rng=np.random.default_rng(411)
    shape=(110,160);w=rng.uniform(-.5,.5,(*shape,2));x=rng.uniform(-.5,.5,(*shape,3))
    p=.10+.2*(x[...,0]+.5);e=np.ones(shape,bool)
    y=(rng.random(shape)<apply_offset(p,w,e,np.array([0.,3.,0.]))).astype(float)
    down=(rng.random(shape)<.1).astype(float)
    effects,groups,corr,daily,counts=diagnose(p,y,down,e,w,x,x[...,1],x[...,2],100)
    assert sum(counts[k] for k in ("tp","fp","fn","tn"))==y.size
    assert counts["fp_down"]+counts["fp_neutral"]==counts["fp"]
    terms,_=choose(effects,corr,["w1","w2"],3)
    assert terms and terms[0][1]=="w1"
    beta,info=fit_offset(p[:100],y[:100],e[:100],w[:100],100)
    assert beta is not None and beta[1]>0
    q=apply_offset(p[100:],w[100:],e[100:],beta)
    assert np.isfinite(q).all() and np.all((q>0)&(q<1))
    assert np.nanmean(daily_brier(q,y[100:],e[100:],100))<np.nanmean(daily_brier(p[100:],y[100:],e[100:],100))
    base,info=fit_offset(p[:100],y[:100],e[:100],w[:100,...,:0],100)
    assert len(base)==1
    assert apply_offset(p[100:],w[100:,...,:0],e[100:],base).shape==p[100:].shape
