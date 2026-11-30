import numpy as np
from research.k_swing.discovery_v26.symbolic_v28 import expressions,select,NAMES

def test_fixed_grammar():
    ranks={k:np.array([[.2,np.nan],[.8,.5]]) for k in NAMES}
    f=dict(expressions(ranks))
    assert len(f)==36
    assert np.isnan(f["mul(P01,P02)"][0,1])
    np.testing.assert_allclose(f["mean(P01,P02)"],ranks["P01"])
    np.testing.assert_allclose(f["mul(P01,P02)"],ranks["P01"]**2)

def test_chronological_selection():
    def row(cost):return {"days":100,"ic":.05,"top_cost_adjusted_mean":cost}
    history={"a":{"train":row(.01),"test":row(-.5)},"b":{"train":row(.005),"test":row(.9)}}
    assert select(history,["train"])=="a"
    history["a"]["test"]=row(5.)
    assert select(history,["train"])=="a"
    history["a"]["train"]=row(-.01)
    history["b"]["train"]=row(0)
    assert select(history,["train"]) is None
