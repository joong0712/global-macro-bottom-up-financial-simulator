import numpy as np
import pytest
from research.k_swing.discovery_v26.candidate_study import day_metrics,evaluate

def test_perfect_rank_and_tails():
    x=np.arange(200,dtype=float)
    y=(x-100)/1000
    n,v=day_metrics(x,y,-x)
    assert n==200
    assert v[0]==pytest.approx(1)
    assert v[2]==0 and v[3]==1
    assert v[5]==pytest.approx(.18)
    assert v[6]==pytest.approx(2)

def test_common_sample_and_missing():
    x=np.arange(200,dtype=float)
    y=x.copy()
    base=-x.copy()
    base[:110]=np.nan
    n,v=day_metrics(x,y,base)
    assert n==200 and v[0]==pytest.approx(1)
    assert np.isnan(v[6])
    n,v=day_metrics(np.ones(200),y,base)
    assert np.isnan(v).all()

def test_two_blocks_and_secondary():
    years=np.array([2020,2021])
    x=np.tile(np.arange(120,dtype=float),(2,1))
    rows=evaluate(x,x,{5:x},years,np.array([120,120]),"K01_20")
    assert len(rows)==2
    assert all(r["days"]==1 and not r["primary"] for r in rows)
    assert all(r["ic"]==pytest.approx(1) and r["common_ic_delta_vs_k01"]==0 for r in rows)
