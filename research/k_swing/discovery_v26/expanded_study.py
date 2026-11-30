"""V27 expanded development only; original V26 rules unchanged."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from .causal_backtest import run as simulate
from ..indicators_v26 import compute
from ..pipeline import panel,config,signals,stats

PERIODS={"2019-2020":("2019-01-01","2020-12-31"),"2021-2022":("2021-01-01","2022-12-31"),"2023-2024":("2023-01-01","2024-12-31")}

YEARS=tuple(range(2017,2025))

def load_market(root):
    files=sorted(root.glob("*.parquet"))
    expected=[root/f"marcap-{y}.parquet" for y in YEARS]
    if files!=expected:
        raise ValueError("Only exact annual 2017-2024 parquet files permitted")
    frames=[]
    for year,path in zip(YEARS,files):
        raw=pd.read_parquet(path,columns=list(panel.RAW_COLUMNS))
        dates=pd.to_datetime(raw.Date,errors="raise")
        if raw.empty or dates.isna().any() or not dates.dt.year.eq(year).all():
            raise ValueError("Annual file date mismatch")
        raw["Date"]=dates.dt.normalize()
        raw=raw.loc[raw.Market.isin(["KOSPI","KOSDAQ"])].copy()
        raw["Code"]=raw.Code.astype(str)
        frames.append(raw)
    raw=pd.concat(frames,ignore_index=True)
    if raw.duplicated(["Date","Code"]).any():
        raise ValueError("Duplicate market rows")
    return panel.build_panel(raw)



def bootstrap(x):
    x=np.asarray(x,dtype=float)
    if len(x)<40 or not np.isfinite(x).all():return [None,None,None]
    rng=np.random.default_rng(20261130)
    starts=rng.integers(0,len(x),size=(5000,int(np.ceil(len(x)/20))))
    idx=((starts[:,:,None]+np.arange(20))%len(x)).reshape(5000,-1)[:,:len(x)]
    means=x[idx].mean(axis=1)
    lo,hi=np.quantile(means,[.025,.975])
    return [float((1+np.sum(means-x.mean()>=x.mean()))/5001),float(lo*252*100),float(hi*252*100)]

def metrics(result):
    d=result.daily
    s=d.strategy.to_numpy()
    b=d.benchmark.to_numpy()
    nav=np.r_[1.,d.marked_nav.to_numpy()]
    if not np.isfinite(s).all() or not np.isfinite(nav).all() or np.any(nav<=0):
        raise ValueError("Invalid account returns")
    out=stats.summarize(d,result.trades)
    p,lo,hi=bootstrap(s-b)
    out.update(excess_p_bootstrap=p,excess_ci95_ann_pct=[lo,hi],
               strategy_mdd_pct=float(100*np.min(nav/np.maximum.accumulate(nav)-1)),
               benchmark_missing_days=int((~np.isfinite(b)).sum()),
               total_net_return_pct=float((nav[-1]-1)*100),
               terminal_cash_only_return_pct=float((result.counters["terminal_cash_only_nav"]-1)*100),
               counters=result.counters)
    return out

def passes(m):
    return bool(m["strategy_cagr_pct"]>0 and m["excess_mean_ann_pct"]>0
                and m["excess_p_bootstrap"] is not None and m["excess_p_bootstrap"]<.05
                and m["terminal_cash_only_return_pct"]>0 and m["benchmark_missing_days"]==0)

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,(np.floating,float)):return float(x) if np.isfinite(x) else None
    if isinstance(x,np.integer):return int(x)
    return x

def run(root,out):
    p=load_market(root)
    eligible=panel.universe(p,config.PRIMARY)
    turnover=panel.average_turnover(p)
    close=p.close.where(p.traded).div(p.factor.cumprod())
    market=np.log(close.where(close>0)).diff().where(eligible).mean(axis=1)
    f=compute(close,p.amount.where(p.traded),market,20,research_end="2024-12-31")
    picks={k:signals.select(f[k].loc["2019":],eligible.loc["2019":],20) for k in ("K01","K02")}
    del close,f
    scenarios={"net":config.PRIMARY,"gross":config.GROSS,"cost_x2":config.PRIMARY.with_(cost_multiplier=2.)}
    def one(period,k,scenario):
        a,b=PERIODS[period]
        result=simulate(p,picks[k],10,a,b,eligible,turnover,scenarios[scenario],data_end=pd.Timestamp(b),research_end="2024-12-31")
        return period,k,scenario,metrics(result)
    # Keep pandas index operations and large panel copies out of concurrent workers.
    report={period:{} for period in PERIODS}
    for period in PERIODS:
        for k in ("K02","K01"):
            report[period][k]={}
            for scenario in scenarios:
                _,_,_,m=one(period,k,scenario)
                report[period][k][scenario]=m
                print(f"portfolio {period} {k} {scenario} complete",flush=True)
    gate=all(passes(report[period]["K02"]["net"]) for period in PERIODS)
    meta=clean({"status":"DEVELOPMENT_ONLY","source_ref":config.MARCAP_REF,"input_years":list(YEARS),
          "holdout_read":False,"decision":"NO_GO", "prior_v26_decision":"NO_GO", "all_three_periods_pass":gate, "validation_reserved":[2025,2026],
          "period_pass":{period:passes(report[period]["K02"]["net"]) for period in PERIODS},
          "results":report,"limitations":["OHLCV execution proxies; official corporate action and delisting recovery unverified",
          "Benchmark frictionless and missing-return filtered; zero-recovery cash stress is not a recovery estimate",
          "All three blocks are development data; 2025 and 2026 reserved for frozen eligible strategies"]})
    out.mkdir(parents=True,exist_ok=True)
    (out/"portfolio_summary.json").write_text(json.dumps(meta,allow_nan=False,indent=2))
    print("EXPANDED_PORTFOLIO_SUMMARY "+json.dumps(meta,allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--data",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True)
    args=a.parse_args();run(args.data,args.out)
