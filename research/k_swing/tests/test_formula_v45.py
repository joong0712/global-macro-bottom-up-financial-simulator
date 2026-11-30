import numpy as np
from research.k_swing.discovery_v26.formula_v45 import LEAVES45,signed_corr,fit_formula,predict_formula,score_diagnostic,gate

def test_signed_fitness_and_gate():
    y=np.arange(10,dtype=float);w=np.ones(10)
    assert signed_corr(y,y,w)>.999
    assert signed_corr(y,-y,w)<-.999
    assert signed_corr(y,w,w)==0
    b=dict(days=100,ic=.05,top_net=.001)
    assert gate(dict(days=100,ic=.1,top_net=.002),b,10,True) is None
    assert gate(dict(days=100,ic=.1,top_net=-.001),b,10,True)=="NONPOSITIVE_NET"
    assert gate(dict(days=100,ic=-.1,top_net=.002),b,10,True)=="NONPOSITIVE_IC"
    assert gate(dict(days=99,ic=.1,top_net=.002),b,10,True)=="INSUFFICIENT_OR_CONSTANT"
    assert gate(dict(days=100,ic=.1,top_net=.002),b,16,True)=="COMPLEXITY"
    assert gate(dict(days=100,ic=.1,top_net=.0011),b,10,True)=="NO_INCREMENTAL_NET"

def test_symbolic_fit_and_prefix():
    rng=np.random.default_rng(45)
    x=rng.uniform(-.5,.5,(102,101,20))
    y=x[:,:,0]*.1
    e=np.ones(y.shape,bool)
    model,audit=fit_formula(x[:100],y[:100],e[:100])
    assert audit["sample_rows"]==4800 and audit["sample_days"]==100
    p=predict_formula(model,x[100:],e[100:])
    assert np.isfinite(p).all()
    assert np.corrcoef(y[100:].ravel(),p.ravel())[0,1]>.7
    e[-1,0]=False
    assert np.isnan(predict_formula(model,x[100:],e[100:])[-1,0])
    d=score_diagnostic(p,y[100:],y[100:],np.sign(y[100:]),e[100:],20)
    assert d["days"]==2 and d["ic"]>.5
    assert score_diagnostic(np.zeros_like(p),y[100:],y[100:],np.sign(y[100:]),e[100:],20)["days"]==0
