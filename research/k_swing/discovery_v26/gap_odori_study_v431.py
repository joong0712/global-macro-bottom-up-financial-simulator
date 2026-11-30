import argparse,json
from pathlib import Path
from itertools import product
import numpy as np
from .dante_only_v429 import load_2026
from .expanded_study import clean
from .gap_odori_v431 import signals,picks_for,simulate,describe
from ..pipeline import panel

def run(root,out):
    p,source=load_2026(root)
    dates=p.sessions[p.sessions.year==2026]
    masks,gap=signals(p)
    turn=panel.average_turnover(p).shift(1).loc[dates].to_numpy(float)
    o,h,l,c,bp=[a.loc[dates].to_numpy(float) for a in (p.open,p.high,p.low,p.close,p.base)]
    gap=gap.loc[dates].to_numpy(float)
    out.mkdir(parents=True,exist_ok=True)
    report=dict(start=str(dates[0].date()),as_of=str(dates[-1].date()),sessions=len(dates),source=source,signals={},portfolios={},daily_proxy=True,custom_model=False)
    for name,mask in masks.items():
        mask=mask.loc[dates].to_numpy(bool);picks=picks_for(mask,turn)
        a=describe(mask,picks,o,h,l,c,gap);report["signals"][name]=a
        print("ODORI_SIGNAL "+json.dumps(clean(dict(tag=name,**a)),allow_nan=False),flush=True)
        for stop,target in list(product((.01,.02,.03),(.01,.02,.03,.05)))+[(None,None)]:
            tag=f"{name}:{stop}:{target}"
            result,trades,nav=simulate(dates,p.close.columns,picks,o,h,l,c,bp,turn,stop,target)
            report["portfolios"][tag]=result
            trades.to_csv(out/(tag.replace(":","_")+"_trades.csv"),index=False)
            nav.to_csv(out/(tag.replace(":","_")+"_nav.csv"),index=False)
            print("ODORI_PORTFOLIO "+json.dumps(clean(dict(tag=tag,**result)),allow_nan=False),flush=True)
    (out/"gap_odori_summary.json").write_text(json.dumps(clean(report),allow_nan=False,indent=2))
    print("ODORI_META "+json.dumps(clean({k:v for k,v in report.items() if k not in ("source","signals","portfolios")}),allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    args=a.parse_args();run(args.data,args.out)
