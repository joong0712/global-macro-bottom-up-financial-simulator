import numpy as np
from research.k_swing.discovery_v26.engine_v38 import symbolic_fit,symbolic_predict,policy_fit,policy_predict,diagnose_failure
from research.k_swing.discovery_v26.expression_v29 import LEAVES

NAMES=list(LEAVES)+["market5","market20","market_vol20","breadth"]+["F%02d"%i for i in range(1,9)]

def fixture():
    rng=np.random.default_rng(38)
    x=rng.uniform(-.5,.5,(105,105,24))
    y=.04*x[:,:,16]+.02*x[:,:,17]
    return x,y,np.ones(y.shape,bool)

def test_symbolic():
    x,y,e=fixture()
    m,a=symbolic_fit(x,y,e,NAMES)
    assert a["sample_rows"]==105*32
    assert a["nodes"]>=1 and a["formula"]
    e[-1,0]=False
    p=symbolic_predict(m,x[-2:],e[-2:])
    assert np.isnan(p[-1,0]) and np.isfinite(p[e[-2:]]).all()

def test_policy_reproducible():
    x,y,e=fixture()
    chosen,a=policy_fit(x,y,e,NAMES)
    b,c=policy_fit(x,y,e,NAMES)
    assert chosen==b and a==c and len(a["trials"])==64
    assert len(chosen)==2 and chosen[0]!=chosen[1]
    assert policy_predict(chosen,x[-2:],e[-2:],NAMES).shape==(2,105)

def test_diagnosis():
    x=diagnose_failure({"days":479,"barrier_ic":.02,"top_net":-.005},
      {"strategy_cagr_pct":-5,"trades":100,"counters":{"stop_exits":70,"stop_beyond_threshold":3}},
      {"strategy_cagr_pct":2})
    codes={z["code"] for z in x["findings"]}
    assert {"RANK_ABSOLUTE_GAP","COST_SENSITIVE","FREQUENT_STOPS","STOP_OVERRUN"}<=codes
    assert "redundancy" in x["unmeasured"] and "INSUFFICIENT_GROSS_EDGE" not in codes


def test_external_gate():
    import pandas as pd
    import pytest
    from research.k_swing.discovery_v26.source_gate_v38 import validate_external
    f=pd.DataFrame({"security_id":["A"],"observed_date":["2023-01-01"],"available_date":["2023-01-03"],
        "revision_id":["r1"],"source_ref":["DART receipt"],"value":[1.]})
    d=pd.bdate_range("2023-01-02",periods=10)
    g=validate_external(f,d,"DART")
    assert g.first_usable_session.iloc[0]==pd.Timestamp("2023-01-04")
    f.loc[0,"available_date"]="2025-01-03"
    with pytest.raises(ValueError,match="held-out"):validate_external(f,d,"DART")
