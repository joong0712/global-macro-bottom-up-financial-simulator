"""Five-minute research approximations, NOT proprietary Dante definitions.
Input: KRX regular session 5m START timestamps, KST local or tz-aware,
code,open,high,low,close,volume,prev_close,prev_sma5,prev_turnover20.
Daily reference fields must be known before open; caller must verify provenance.
No daily proxy, no automatic data acquisition, no orders.
"""
import numpy as np
import pandas as pd
from ..pipeline import config

def prepare(raw):
    a=raw.copy()
    needed={"timestamp","code","open","high","low","close","volume","prev_close","prev_turnover20"}
    if not needed<=set(a):raise ValueError("Missing 5-minute data/reference fields")
    a["timestamp"]=pd.to_datetime(a.timestamp)
    if a.timestamp.dt.tz is not None:a["timestamp"]=a.timestamp.dt.tz_convert("Asia/Seoul").dt.tz_localize(None)
    a["code"]=a.code.astype(str).str.zfill(6)
    a=a.sort_values(["code","timestamp"]).reset_index(drop=True)
    a["day"]=a.timestamp.dt.normalize()
    if a.duplicated(["code","timestamp"]).any():raise ValueError("Duplicate bars")
    if not a.code.str.fullmatch(r"\d{5}0").all():raise ValueError("Only common shares")
    for k in ["open","high","low","close","volume","prev_close","prev_turnover20"]:
        a[k]=pd.to_numeric(a[k],errors="raise")
    if not np.isfinite(a[["open","high","low","close","volume","prev_close","prev_turnover20"]]).all().all():raise ValueError("Nonfinite input")
    if ((a[["open","high","low","close","prev_close"]]<=0).any(axis=1)|(a.volume<0)|(a.prev_turnover20<0)|(a.high<a[["open","close"]].max(axis=1))|(a.low>a[["open","close"]].min(axis=1))).any():raise ValueError("Invalid OHLCV")
    for (_,day),g in a.groupby(["code","day"],sort=False):
        expected=pd.date_range(day+pd.Timedelta(hours=9),periods=76,freq="5min")
        if not g.timestamp.reset_index(drop=True).equals(pd.Series(expected,name="timestamp")):raise ValueError("Incomplete or nonregular session")
        if g.prev_close.nunique()!=1 or g.prev_turnover20.nunique()!=1:raise ValueError("Reference changed within session")
        if "prev_sma5" in g and g.prev_sma5.nunique(dropna=False)!=1:raise ValueError("Prior SMA changed within session")
    # No rolling across a gap in the supplied symbol's session history relative to the provided calendar.
    days=pd.Index(sorted(a.day.unique()));idx={d:i for i,d in enumerate(days)}
    a["session_index"]=a.day.map(idx)
    g=a.groupby("code",sort=False)
    breaks=g.session_index.diff().gt(1)|(g.prev_close.transform(lambda x:x)!=g.close.shift(1)).fillna(False)&a.timestamp.dt.hour.eq(9)&a.timestamp.dt.minute.eq(0)
    a["segment"]=breaks.groupby(a.code).cumsum()
    q=a.groupby(["code","day"],sort=False)
    for n in (5,20,60):a[f"ma{n}"]=q.close.transform(lambda x:x.rolling(n,min_periods=n).mean())
    def lag(col,n=1):return a.groupby(["code","day"],sort=False)[col].shift(n)
    def cross(x,y):return (a[x]>a[y])&(lag(x)<=lag(y))
    a["odori"]=cross("close","ma5")&(a.ma5>=lag("ma5"))&(lag("ma5")<lag("ma5",4))
    a["256_cross"]=cross("ma5","ma20")&(a.ma20<a.ma60)&(a.ma5<a.ma60)&(a.close>=a.ma20)
    earlier=a.groupby(["code","day"],sort=False)["256_cross"].transform(lambda x:x.shift(1).rolling(20,min_periods=20).max().eq(1))
    a["256_support"]=earlier&(a.ma20<a.ma5)&(a.ma5<a.ma60)&(a.low>=a.ma20*.97)&(a.low<=a.ma20*1.02)&(a.close>=a.ma20)&(a.close>a.open)
    a["gap_odori"]=False
    if "prev_sma5" in a:
        z=pd.to_numeric(a.prev_sma5,errors="raise")
        a["gap_odori"]=a.timestamp.dt.strftime("%H:%M").eq("09:00")&(a.open>z)&(a.prev_close<=z)&(a.open>a.prev_close)&(a.close>=a.open)
    a["priority"]=a.close*a.volume
    return a

def simulate(raw,pattern,stop,target,capital=2_000_000):
    if pattern not in ("odori","gap_odori","256_cross","256_support") or stop not in (.01,.02) or target not in (.01,.02,.03):raise ValueError("Unregistered")
    if pattern=="gap_odori" and "prev_sma5" not in raw:raise ValueError("Missing prior daily SMA5")
    a=prepare(raw);cash=float(capital);trades=[];nav=[cash];ambiguous=0;blocked=0;fees=0.
    for day,d in a.groupby("day",sort=True):
        if not pd.Timestamp("2026-01-02")<=day<=pd.Timestamp("2026-11-26"):continue
        pos={};pending=[];entered=set()
        for ts,g in d.groupby("timestamp",sort=True):
            g=g.set_index("code")
            def sell(code,price,reason):
                nonlocal cash,fees
                n,cost,sl,lo,hi,mark=pos.pop(code)
                gross=n*price;proceeds=gross*(1-sl)*(1-config.COMMISSION-config.sell_tax(day))
                cash+=proceeds;fees+=gross-proceeds
                trades.append(dict(day=str(day.date()),code=code,net=proceeds-cost,ret=proceeds/cost-1,reason=reason))
            # Open exits first. No credit from later high/low exits to opening entries.
            for code,t in list(pos.items()):
                z=g.loc[code];n,cost,sl,lo,hi,mark=t
                if z.volume==0 or z.open/z.prev_close-1<=-.295:continue
                if ts.strftime("%H:%M")=="15:15":sell(code,z.open,"scheduled_close")
                elif z.open<=lo:sell(code,z.open,"stop_gap")
                elif z.open>=hi:sell(code,hi,"target_gap")
                else:pos[code]=(n,cost,sl,lo,hi,z.open)
            for code in pending:
                if len(entered)>=3 or len(pos)>=3 or code in entered or ts.strftime("%H:%M")>="15:15":continue
                z=g.loc[code];o=z.open
                if z.volume<=0 or abs(o/z.prev_close-1)>=.295 or o<1000 or z.prev_turnover20<1e9:continue
                sl=config.slippage(z.prev_turnover20);unit=o*(1+sl)*(1+config.COMMISSION)
                equity=cash+sum(t[0]*t[-1] for t in pos.values())
                n=int(max(0,min(cash/unit,equity/3/unit,equity*.005/(o*stop))))
                if n==0:continue
                cost=n*unit;cash-=cost;fees+=cost-n*o;pos[code]=(n,cost,sl,o*(1-stop),o*(1+target),o);entered.add(code)
            pending=[]
            for code,t in list(pos.items()):
                z=g.loc[code];n,cost,sl,lo,hi,mark=t
                if z.volume==0 or z.close/z.prev_close-1<=-.295:
                    if ts.strftime("%H:%M")=="15:15":blocked+=1
                    continue
                if z.low<=lo and z.high>=hi:ambiguous+=1
                if z.low<=lo:sell(code,lo,"stop")
                elif z.high>=hi:sell(code,hi,"target")
                elif ts.strftime("%H:%M")=="15:15":raise ValueError("Scheduled exit blocked; no valid day-only performance")
                else:pos[code]=(n,cost,sl,lo,hi,z.close)
            if ts.strftime("%H:%M")<="15:05":
                p=g.loc[g[pattern]&g.volume.gt(0)&g.prev_turnover20.ge(1e9)].sort_values("priority",ascending=False,kind="stable")
                pending=list(p.index)
            nav.append(cash+sum(t[0]*t[-1] for t in pos.values()))
        if pos:raise ValueError("Unexecutable end-session exit: no valid day-only performance")
    z=np.array(nav);pnl=np.array([t["net"] for t in trades]);ret=np.array([t["ret"] for t in trades])
    loss=-pnl[pnl<0].sum()
    return dict(net_return_pct=100*(cash/capital-1),closed=len(pnl),win_rate_pct=100*np.mean(pnl>0) if len(pnl) else None,average_net_trade_pct=100*ret.mean() if len(pnl) else None,profit_factor=pnl[pnl>0].sum()/loss if loss else None,mdd_pct=100*np.min(z/np.maximum.accumulate(z)-1),costs_krw=fees,ambiguous=ambiguous,blocked=blocked,observed_symbol_days=int(a[["code","day"]].drop_duplicates().shape[0]),observed_days=int(a.day.nunique()),observed_codes=int(a.code.nunique()),trades=trades)
