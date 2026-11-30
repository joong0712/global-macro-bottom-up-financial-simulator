import numpy as np
import pandas as pd
from scipy.special import logit
from research.k_swing.discovery_v26.technical_v420 import technical_features,funnel,corrected,ranking
from research.k_swing.discovery_v26.probability_v46 import selected_indices

def test_indicators_causal_and_cloud():
    rng=np.random.default_rng(420)
    cl=pd.DataFrame(100*np.exp(rng.normal(.001,.01,(260,4)).cumsum(0)))
    hi=cl*1.01;lo=cl*.99;v=pd.DataFrame(rng.uniform(1e4,1e5,cl.shape))
    a={name:z for group,name,z in technical_features(cl,hi,lo,v)}
    b={name:z for group,name,z in technical_features(*(z.iloc[:230] for z in (cl,hi,lo,v)))}
    assert len(a)==18
    for k in a:pd.testing.assert_frame_equal(a[k].iloc[:230],b[k],rtol=1e-7,atol=1e-8)
    def mid(n):return (hi.rolling(n).max()+lo.rolling(n).min())/2
    cloud=np.maximum(((mid(9)+mid(26))/2).shift(26),mid(52).shift(26))
    pd.testing.assert_frame_equal(a["cloud_distance"],np.log(cl/cloud))
    assert ((a["rsi14"].dropna()>=0)&(a["rsi14"].dropna()<=100)).all().all()
    assert (a["cmf20"].dropna().abs()<=1+1e-10).all().all()

def test_fixed_funnel_and_probability_correction():
    p=np.linspace(.05,.95,100)[None,:];e=np.ones(p.shape,bool);top=funnel(p,e)
    assert top.sum()==20
    x=np.ones((*p.shape,1));q=corrected(p,x,e,top,np.array([10.,-10.]))
    np.testing.assert_array_equal(p[~top],q[~top])
    assert np.max(np.abs(logit(p)-logit(q)))<=.250001
    s=ranking(q,e,top)
    assert s[top].min()>s[~top].max()
    for f in (.01,.05,.10):assert top[0,selected_indices(s[0],e[0],f)].all()
