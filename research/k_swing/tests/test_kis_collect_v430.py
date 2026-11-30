import numpy as np
import pandas as pd
import pytest
from research.k_swing.discovery_v26.kis_collect_v430 import normalize,aggregate
from research.k_swing.discovery_v26.dante_intraday_v430 import prepare,simulate

def rows():
    day="20261102"
    t=pd.date_range("2026-11-02 09:00",periods=380,freq="min").append(pd.DatetimeIndex(["2026-11-02 15:30"]))
    return [dict(stck_bsop_date=day,stck_cntg_hour=x.strftime("%H%M%S"),stck_oprc="10000",stck_hgpr="10000",stck_lwpr="10000",stck_prpr="10000",cntg_vol="100") for x in t]

def test_aggregate_and_auction():
    a=normalize(rows(),"20261102")
    z=aggregate(a,"20261102","005930",10000,10000,1e10,10000,38100)
    assert len(z)==76 and z.volume.sum()==38000
    assert z.timestamp.iloc[-1]==pd.Timestamp("2026-11-02 15:15")
    assert len(prepare(z))==76
    assert simulate(z,"odori",.01,.02)["closed"]==0
    with pytest.raises(ValueError):aggregate(a,"20261102","005930",10000,10000,1e10,10000,38000)
    with pytest.raises(ValueError):normalize(rows()[1:],"20261102")
    with pytest.raises(ValueError):normalize(rows()+rows()[:1],"20261102")
