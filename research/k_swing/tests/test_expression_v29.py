import numpy as np
import pandas as pd
import pytest
from research.k_swing.discovery_v26.expression_v29 import Tree,LEAVES,grammar,normalize,evaluate,pareto,choose
from research.k_swing.discovery_v26.expression_study import diagnose

def fixture():
    rng=np.random.default_rng(29)
    dates=pd.bdate_range("2023-01-02",periods=50)
    frames={k:pd.DataFrame(rng.normal(size=(50,4)),index=dates,columns=list("abcd")) for k in LEAVES}
    return frames,frames["ret"].notna()

def test_grammar():
    g=grammar()
    assert g==grammar()
    assert len(g)==len({t.name for t in g})==120
    assert max(t.nodes for t in g)==3
    with pytest.raises(ValueError):Tree("future",("ret",))
    with pytest.raises(ValueError):Tree("mul",("ret","gap"))

def test_all_trees_prefix():
    f,e=fixture()
    rank=normalize(f,e)
    prefix=normalize({k:v.iloc[:35] for k,v in f.items()},e.iloc[:35])
    for t in grammar():
        pd.testing.assert_frame_equal(evaluate(t,rank,e).iloc[:35],evaluate(t,prefix,e.iloc[:35]))

def test_missing_and_sealed():
    f,e=fixture()
    f["ret"].iloc[25,0]=np.nan
    r=normalize(f,e)
    assert np.isnan(evaluate(Tree("mean5",("ret",)),r,e).iloc[29,0])
    assert np.isnan(evaluate(Tree("mul",("gap","ret")),r,e).iloc[25,0])
    for a in (*f.values(),e):a.index=pd.bdate_range("2025-01-01",periods=len(a))
    with pytest.raises(ValueError,match="Outside"):normalize(f,e)

def test_pareto_and_train_isolation():
    assert pareto({"a":(1,2),"b":(2,1),"c":(1,1)})==["a","b"]
    def row(net,ic=.05):return dict(days=100,coverage=.8,ic=ic,net_top=net,downside=.25)
    trees={"ret":Tree("leaf",("ret",)),"gap":Tree("leaf",("gap",))}
    hist={"ret":{"train":row(.01),"test":row(-.1)},"gap":{"train":row(.005),"test":row(.9)}}
    assert choose(hist,trees,["train"])[0]=="ret"
    hist["ret"]["test"]=row(-.9)
    assert choose(hist,trees,["train"])[0]=="ret"
    hist["ret"]["train"]=row(-.01);hist["gap"]["train"]=row(.0)
    assert choose(hist,trees,["train"])==(None,[])

def test_diagnose_cost_and_coverage():
    x=np.tile(np.arange(100,dtype=float),(60,1))
    y=x/1000
    cost=np.full_like(x,.99)
    years=np.full(60,2019)
    # A full matched universe is used; no synthetic outcomes for missing blocks.
    d=diagnose(x,y,cost,years,np.ones_like(x,dtype=bool))["2019-2020"]
    assert d["ic"]==pytest.approx(1)
    assert d["coverage"]==1
    assert d["net_top"]==pytest.approx(((1+y[0,-10:])*.99-1).mean())
