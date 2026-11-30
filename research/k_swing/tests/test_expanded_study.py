from pathlib import Path
import pandas as pd
import pytest
from research.k_swing.discovery_v26.expanded_study import load_market, YEARS, PERIODS
from research.k_swing.indicators_v26 import compute

@pytest.mark.parametrize("forbidden",[2025,2026])
def test_validation_filename_rejected_before_read(tmp_path,monkeypatch,forbidden):
    for y in (*YEARS,forbidden):
        (tmp_path/f"marcap-{y}.parquet").touch()
    monkeypatch.setattr(pd,"read_parquet",lambda *a,**k:pytest.fail("must not read any parquet"))
    with pytest.raises(ValueError,match="Only exact"):
        load_market(tmp_path)

def test_indicator_boundary():
    d=pd.bdate_range("2023-01-01",periods=40)
    c=pd.DataFrame({"a":range(100,140)},index=d,dtype=float)
    q=c*1e6
    m=c.a.pct_change()
    with pytest.raises(ValueError,match="Forbidden"):
        compute(c,q,m,20)
    assert len(compute(c,q,m,20,research_end="2024-12-31")["K02"])==40
    c.index=pd.bdate_range("2025-01-01",periods=40)
    q.index=c.index
    m.index=c.index
    with pytest.raises(ValueError,match="Forbidden"):
        compute(c,q,m,20,research_end="2024-12-31")

def test_fixed_split():
    assert YEARS==tuple(range(2017,2025))
    assert list(PERIODS)==["2019-2020","2021-2022","2023-2024"]
