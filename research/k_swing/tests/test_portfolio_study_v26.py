import numpy as np
from research.k_swing.discovery_v26.portfolio_study import bootstrap,passes

def test_bootstrap_deterministic_and_missing_rejected():
    x=np.full(100,.001)
    assert bootstrap(x)==bootstrap(x)
    assert bootstrap(x)[0]<.05
    x[0]=np.nan
    assert bootstrap(x)==[None,None,None]

def test_gate_rejects_every_failure():
    m=dict(strategy_cagr_pct=1.,excess_mean_ann_pct=2.,excess_p_bootstrap=.01,
           terminal_cash_only_return_pct=1.,benchmark_missing_days=0)
    assert passes(m)
    for k,v in [("strategy_cagr_pct",0),("excess_mean_ann_pct",0),
                ("excess_p_bootstrap",.05),("excess_p_bootstrap",None),
                ("terminal_cash_only_return_pct",0),("benchmark_missing_days",1)]:
        assert not passes(dict(m,**{k:v}))
