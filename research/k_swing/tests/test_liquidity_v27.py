import numpy as np
import pandas as pd
import pytest
from research.k_swing.discovery_v26.liquidity_v27 import compute
from research.k_swing.discovery_v26.liquidity_study import holm

def fixture():
    d=pd.bdate_range("2023-01-02",periods=80)
    o=pd.DataFrame(100.,index=d,columns=["a","b"])
    r=np.tile([.02,-.01],40)
    c=o.mul(np.exp(r),axis=0)
    q=o*1e8
    return o,c,q,o.notna()

def test_known_asymmetry():
    o,c,q,e=fixture()
    f=compute(o,c,q,e)
    assert f["L01"].iloc[-1,0]==pytest.approx(.01)
    assert f["L02"].iloc[-1,0]==pytest.approx(1/3)
    assert f["L03"].iloc[-1,0]==pytest.approx(0)
    assert f["L01"].iloc[:19].isna().all().all()

def test_missing_and_prefix():
    o,c,q,e=fixture()
    f=compute(o,c,q,e)
    c.iloc[60:]*=2
    q.iloc[60:]*=3
    changed=compute(o,c,q,e)
    for k in f:pd.testing.assert_frame_equal(f[k].iloc[:60],changed[k].iloc[:60])
    q.iloc[59,0]=0
    assert all(pd.isna(v.iloc[59,0]) for v in compute(o,c,q,e).values())

def test_sealed_dates():
    o,c,q,e=fixture()
    for x in (o,c,q,e):x.index=pd.bdate_range("2025-01-01",periods=80)
    with pytest.raises(ValueError,match="Outside"):
        compute(o,c,q,e)

def test_holm():
    assert holm({"a":.01,"b":.03,"c":.2,"d":.9})==pytest.approx({"a":.04,"b":.09,"c":.4,"d":.9})
