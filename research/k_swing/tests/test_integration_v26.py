import numpy as np
import pandas as pd
from research.k_swing.discovery_v26.runner import run, flatten

def test_flatten_preserves_cells():
    f=pd.DataFrame([[1,np.nan],[3,4]],index=pd.bdate_range("2019-01-01",periods=2),columns=["b","a"])
    s=flatten(f)
    assert len(s)==4 and s.isna().sum()==1
    assert s.iloc[2]==3

def test_parallel_integration():
    rng=np.random.default_rng(26)
    dates=pd.bdate_range("2020-01-01",periods=240)
    close=pd.DataFrame(100*np.exp(np.cumsum(rng.normal(0,.02,(240,120)),axis=0)),index=dates)
    amount=pd.DataFrame(rng.uniform(1e8,1e9,close.shape),index=dates)
    market=pd.Series(rng.normal(0,.01,len(dates)),index=dates)
    eligible=close.notna()
    x=flatten(close.pct_change())
    legacy=pd.DataFrame({"a":x,"b":-x})
    controls=pd.DataFrame({"liquidity":flatten(amount)})
    out=run(close,close,amount,market,eligible,legacy,controls)
    assert len(out["C"])==240
    assert len(out["holm"])==6 and len(out["D"])==6
    assert out["A"]["cluster"].nunique()==1
    assert not out["deciles_daily"].empty
    assert not out["B"].empty
