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


def test_market_pattern_labels_and_counts():
    from research.k_swing.discovery_v26.market_patterns import forward_labels,summarize
    d=pd.DatetimeIndex(["2020-12-28","2020-12-29","2020-12-30","2021-01-04","2021-01-05","2021-01-06"])
    op=pd.DataFrame(100.,index=d,columns=["a","b","c"])
    cl=op.copy()
    cl.iloc[1]=[110.,90.,100.]
    cl.iloc[4]=[110.,90.,100.]
    eligible=op.notna()
    eligible.iloc[0,2]=False
    op.iloc[2,0]=np.nan
    y=forward_labels(op,cl,eligible,1)
    assert y.iloc[0,0]==pytest.approx(.1)
    assert y.iloc[0,1]==pytest.approx(-.1)
    assert pd.isna(y.iloc[0,2])
    assert pd.isna(y.iloc[1,0])
    assert y.iloc[2].isna().all() and y.iloc[-1].isna().all()
    result=summarize(np.ones((6,3,1)),["feature"],y,eligible,d,1)
    for _,g in result.groupby("period"):
        assert g.group_rows.sum()==g.eligible_rows.iloc[0]
    assert result.loc[(result.period=="2019-2020")&(result.group=="up"),"group_rows"].item()==1

def test_market_pattern_forbidden_year():
    from research.k_swing.discovery_v26.market_patterns import forward_labels
    x=pd.DataFrame([100.,100.],index=pd.to_datetime(["2022-12-29","2023-01-02"]))
    with pytest.raises(ValueError,match="2019-2022"):
        forward_labels(x,x,x.notna(),1)
