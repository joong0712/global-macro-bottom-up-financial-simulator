import numpy as np
import pandas as pd
import pytest
from research.k_swing.discovery_v26.nested_v30 import Node,build,valid,replace,search,evaluate
from research.k_swing.discovery_v26.expression_v29 import LEAVES,normalize

def test_canonical():
    a=Node("ret");b=Node("gap")
    assert build("mul",(a,b))==build("mul",(b,a))
    with pytest.raises(ValueError):build("mul",(a,a))
    with pytest.raises(ValueError):build("neg",(build("neg",(a,)),))
    t=build("mean5",(build("mul",(a,b)),))
    assert valid(t) and t.nodes==4 and t.depth==2
    assert replace(t,(0,),a).name=="mean5(ret)"

@pytest.mark.parametrize("method",["random","gp"])
def test_search(method):
    def score(t):return {"train":dict(days=100,coverage=.8,ic=.04,net_top=.01/t.nodes,downside=.25)}
    a=search(method,20261130,["train"],score)
    b=search(method,20261130,["train"],score)
    assert a==b and len(a[0])==64
    assert all(valid(t) for t in a[0].values())
    assert a[3] in a[0]
    if method=="gp":assert set(a[2].values())=={0,1,2,3}
    with pytest.raises(ValueError,match="non-training"):search(method,20261130,["train"],lambda t:{"test":{}})

def test_prefix():
    rng=np.random.default_rng(30)
    d=pd.bdate_range("2023-01-02",periods=50)
    f={k:pd.DataFrame(rng.normal(size=(50,5)),index=d) for k in LEAVES}
    e=f["ret"].notna()
    rank=normalize(f,e)
    short=normalize({k:v.iloc[:35] for k,v in f.items()},e.iloc[:35])
    trees=search("random",20261130,["train"],lambda t:{"train":dict(days=100,coverage=.8,ic=.03,net_top=.01,downside=.2)})[0]
    for t in trees.values():pd.testing.assert_frame_equal(evaluate(t,rank,e).iloc[:35],evaluate(t,short,e.iloc[:35]))
