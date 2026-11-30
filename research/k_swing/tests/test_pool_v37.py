import numpy as np
from research.k_swing.discovery_v26.pool_v37 import centered_rank,library,select,pool_score,holm
from research.k_swing.discovery_v26.expression_v29 import LEAVES

def test_library_and_selection():
    rng=np.random.default_rng(37)
    x=rng.normal(size=(110,105,24));e=np.ones(x.shape[:2],bool)
    names=list(LEAVES)+["market5","market20","market_vol20","breadth"]+["F%02d"%i for i in range(1,9)]
    lib=library(x,e,names)
    assert len(lib)==48
    y=.02*lib["+F03"]+.01*lib["+F06"]
    chosen,log=select(lib,y,e,lib["+F08"])
    assert 1<=len(chosen)<=4 and len(set(chosen))==len(chosen)
    assert "+F03" in chosen and "-F03" not in chosen
    assert len(log)<=192
    assert pool_score(lib,chosen).shape==e.shape

def test_abstention_and_rank_missing():
    rng=np.random.default_rng(37);a=rng.normal(size=(105,101));e=np.ones(a.shape,bool)
    e[0,0]=False
    z=centered_rank(a,e);assert np.isnan(z[0,0])
    chosen,_=select({"a":z},z,e,z)
    assert chosen==[]
    assert holm({"a":.01,"b":.03,"c":.04})=={"a":.03,"b":.06,"c":.06}
