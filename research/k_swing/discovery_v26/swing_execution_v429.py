"""Long-only execution proxies; conservative same-bar ordering."""
import numpy as np
import pandas as pd
from ..pipeline import config

def simulate(dates,codes,picks,op,hi,lo,cl,rawop,rawcl,base,turn,entry,target,capital=2_000_000,stop=.03,holding=5):
    if entry not in ("next_open","confirmed_open") or target not in (.05,.10,.15) or stop not in (.03,.05) or holding not in (5,10,20):raise ValueError("Unregistered")
    if len(dates)!=len(picks) or any(a.shape!=op.shape for a in (hi,lo,cl,rawop,rawcl,base,turn)):raise ValueError("Shape")
    if not len(dates) or any(d.year!=2026 for d in dates):raise ValueError("Only 2026")
    cash=float(capital);pos={};logs=[];nav=[];counter=dict(signals=0,entered=0,already_held=0,capacity=0,gap_skip=0,untradeable_entry=0,confirmation_skip=0,size_skip=0,ambiguous=0,blocked_days=0,stop_gap=0)
    fees=0.;comm=config.COMMISSION
    def mark():return cash+sum(t["units"]*t["mark"] for t in pos.values())
    def sell(j,i,price,reason):
        nonlocal cash,fees
        t=pos.pop(j);sl=t["slip"];tax=config.sell_tax(dates[i]);gross=t["units"]*price
        proceeds=gross*(1-sl)*(1-comm-tax)
        cash+=proceeds;fees+=gross-proceeds
        logs.append(dict(code=str(codes[j]),signal=str(dates[t["signal"]].date()),entry_date=str(dates[t["day"]].date()),exit_date=str(dates[i].date()),entry_raw=t["raw"],shares=t["shares"],entry_cost=t["cost"],proceeds=proceeds,net_pnl=proceeds-t["cost"],net_return=proceeds/t["cost"]-1,reason=reason,holding_sessions=i-t["day"]+1))
    def valid(i,j):
        o,h,l,c=op[i,j],hi[i,j],lo[i,j],cl[i,j]
        return bool(np.isfinite([o,h,l,c,rawop[i,j],rawcl[i,j],base[i,j]]).all() and o>0 and l>0 and base[i,j]>0 and h>=max(o,c) and l<=min(o,c))
    def blocked(i,j):
        return rawop[i,j]/base[i,j]-1<=-.295 or rawcl[i,j]/base[i,j]-1<=-.295
    for i,d in enumerate(dates):
        # Only existing positions can exit at this open; cash from intraday exits is unavailable for opening purchases.
        for j,t in list(pos.items()):
            if not np.isfinite([op[i,j],rawop[i,j],base[i,j]]).all() or min(op[i,j],rawop[i,j],base[i,j])<=0:
                t["pending"]=True;counter["blocked_days"]+=1;continue
            if rawop[i,j]/base[i,j]-1<=-.295:
                t["pending"]=True;counter["blocked_days"]+=1;continue
            t["mark"]=op[i,j]
            if t["pending"]:sell(j,i,op[i,j],"deferred_open")
            elif op[i,j]<=t["lower"]:
                counter["stop_gap"]+=1;sell(j,i,op[i,j],"stop_gap")
            elif op[i,j]>=t["upper"]:sell(j,i,t["upper"],"target_gap")
        sig=i-(1 if entry=="next_open" else 2)
        if sig>=0:
            for j in picks[sig]:
                j=int(j);counter["signals"]+=1
                if entry=="confirmed_open" and not (np.isfinite(cl[i-1,j]) and np.isfinite(hi[sig,j]) and cl[i-1,j]>hi[sig,j]):
                    counter["confirmation_skip"]+=1;continue
                if j in pos:counter["already_held"]+=1;continue
                if len(pos)>=3:counter["capacity"]+=1;continue
                # Entry only uses opening quote and previous-close information, not current high/low/close.
                o=op[i,j];r=rawop[i,j];bp=base[i,j];prev=cl[i-1,j]
                if not np.isfinite([o,r,bp,prev,turn[sig,j]]).all() or min(o,r,bp,prev)<=0 or abs(r/bp-1)>=.295:
                    counter["untradeable_entry"]+=1;continue
                if abs(o/prev-1)>.03:
                    counter["gap_skip"]+=1;continue
                equity=mark();sl=config.slippage(turn[sig,j]);unit=r*(1+sl)*(1+comm)
                n=int(max(0,min(cash/unit,equity/3/unit,equity*.005/(r*stop))))
                if n<=0:counter["size_skip"]+=1;continue
                cost=n*unit;cash-=cost;fees+=cost-n*r
                pos[j]=dict(day=i,signal=sig,units=n*r/o,shares=n,raw=r,cost=cost,slip=sl,mark=o,lower=o*(1-stop),upper=o*(1+target),pending=False)
                counter["entered"]+=1
        # Intraday and close events cannot fund this day's opening entries.
        for j,t in list(pos.items()):
            if not valid(i,j):
                if not t["pending"]:counter["blocked_days"]+=1
                t["pending"]=True;continue
            t["mark"]=cl[i,j]
            if blocked(i,j):
                if not t["pending"]:counter["blocked_days"]+=1
                t["pending"]=True;continue
            if t["pending"]:continue
            hitlo=lo[i,j]<=t["lower"];hithi=hi[i,j]>=t["upper"]
            if hitlo and hithi:counter["ambiguous"]+=1
            if hitlo:sell(j,i,t["lower"],"stop")
            elif hithi:sell(j,i,t["upper"],"target")
            elif i-t["day"]>=holding-1:sell(j,i,cl[i,j],"expiry")
        equity=mark()
        if equity<=0 or cash<-.001:raise ValueError("Invalid account")
        nav.append(dict(date=str(d.date()),nav=equity,cash=cash,positions=len(pos),exposure=(equity-cash)/equity))
    ndf=pd.DataFrame(nav);tdf=pd.DataFrame(logs)
    z=np.r_[capital,ndf.nav.to_numpy()];pnl=tdf.net_pnl.to_numpy() if len(tdf) else np.array([]);ret=tdf.net_return.to_numpy() if len(tdf) else np.array([])
    win=pnl[pnl>0].sum();loss=-pnl[pnl<0].sum()
    summary=dict(net_return_pct=100*(z[-1]/capital-1),end_nav=float(z[-1]),mdd_pct=100*np.min(z/np.maximum.accumulate(z)-1),cash_only_stress_pct=100*(cash/capital-1),closed=len(pnl),win_rate_pct=100*np.mean(pnl>0) if len(pnl) else None,average_net_trade_pct=100*np.mean(ret) if len(ret) else None,profit_factor=win/loss if loss else None,mean_exposure_pct=100*ndf.exposure.mean(),unresolved=len(pos),unresolved_codes=[str(codes[j]) for j in pos],costs_krw=fees,counters=counter,exit_reasons=tdf.reason.value_counts().to_dict() if len(tdf) else {})
    return summary,ndf,tdf
