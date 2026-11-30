import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from research.k_swing.discovery_v26.market_correlation import daily_spearman,load_market

def test_exact_pairwise_spearman():
    rng=np.random.default_rng(26)
    x=rng.integers(0,12,size=(240,8)).astype(float)
    x[:20,1:3]=np.nan
    x[10:45,3]=np.nan
    x[:,4]=1
    x[:150,5]=np.nan
    x[50,6]=np.inf
    x[:,7]=-x[:,0]
    corr,n=daily_spearman(x)
    for i in range(x.shape[1]):
        for j in range(x.shape[1]):
            mask=np.isfinite(x[:,i])&np.isfinite(x[:,j])
            assert n[i,j]==mask.sum()
            if mask.sum()<100 or np.unique(x[mask,i]).size<2 or np.unique(x[mask,j]).size<2:
                assert np.isnan(corr[i,j])
            else:
                assert corr[i,j]==pytest.approx(spearmanr(x[mask,i],x[mask,j]).statistic,abs=1e-12)

def test_forbidden_file_rejected_before_read(tmp_path,monkeypatch):
    for y in range(2017,2024):
        (tmp_path/f"marcap-{y}.parquet").touch()
    def forbidden(*args,**kwargs):
        pytest.fail("read attempted before filename guard")
    monkeypatch.setattr(pd,"read_parquet",forbidden)
    with pytest.raises(ValueError,match="Only exact"):
        load_market(tmp_path)

def test_wrong_year_rejected_after_parse(tmp_path,monkeypatch):
    for y in range(2017,2023):
        (tmp_path/f"marcap-{y}.parquet").touch()
    monkeypatch.setattr(pd,"read_parquet",lambda *a,**k:pd.DataFrame({"Date":["2023-01-02"]}))
    with pytest.raises(ValueError,match="date mismatch"):
        load_market(tmp_path)
