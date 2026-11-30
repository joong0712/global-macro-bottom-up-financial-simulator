import argparse,json
from pathlib import Path
from itertools import product
import numpy as np
from .dante_only_v429 import load_2026
from .expanded_study import clean
from .gap_odori_v431 import describe
from .daytrade_v432 import masks,select,simulate
from ..pipeline import panel

def run(root,out):
    p,source=load_2026(root);mm,gap=masks(p)
    turn=panel.average_turnover(p).shift(1)
    out.mkdir(parents=True,exist_ok=True)
    report=dict(source=source,custom_model=False,daily_proxy=True,periods={},results={})
    for period,dates in (("historical",p.sessions[(p.sessions.year>=2023)&(p.sessions.year<=2024)]),("recent",p.sessions[p.sessions.year==2026])):
        report["periods"][period]=dict(start=str(dates[0].date()),end=str(dates[-1].date()),days=len(dates))
        o,h,l,c,bp,t,g=[a.loc[dates].to_numpy(float) for a in (p.open,p.high,p.low,p.close,p.base,turn,gap)]
        for name,mask in mm.items():
            a=mask.loc[dates].to_numpy(bool)
            for slots in (1,3):
                picks=select(a,t,slots)
                diag=describe(a,picks,o,h,l,c,g)
                print("DAY432_SIGNAL "+json.dumps(clean(dict(period=period,tag=name,slots=slots,**diag)),allow_nan=False),flush=True)
                for stop,target,order in product((.01,.02),(.01,.02,.03,.05),("stop_first","target_first")):
                    tag=f"{name}:{slots}:{stop}:{target}:{order}"
                    result,trades,nav=simulate(dates,p.close.columns,picks,o,h,l,c,bp,t,stop,target,slots=slots,order=order)
                    report["results"][period+":"+tag]=result
                    print("DAY432_RESULT "+json.dumps(clean(dict(period=period,tag=tag,**result)),allow_nan=False),flush=True)
    good=[]
    for tag,a in report["results"].items():
        if not tag.startswith("recent:") or not tag.endswith("stop_first"):continue
        prior=report["results"]["historical:"+tag.split(":",1)[1]]
        if all(x["valid_daily_proxy"] and x["closed"]>=30 and x["net_return_pct"]>0 for x in (a,prior)):
            good.append(dict(tag=tag.split(":",1)[1],recent=a,historical=prior))
    print("DAY432_ROBUST "+json.dumps(clean(good),allow_nan=False),flush=True)
    print("DAY432_META "+json.dumps(clean(dict(periods=report["periods"],count=len(report["results"]),robust_count=len(good))),allow_nan=False),flush=True)
    (out/"daytrade_summary.json").write_text(json.dumps(clean(report),allow_nan=False,indent=2))

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    args=a.parse_args();run(args.data,args.out)
