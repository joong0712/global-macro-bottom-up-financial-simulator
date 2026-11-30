"""Daily OHLC approximation of opening gap Odori. No overnight or model score."""
import numpy as np
import pandas as pd
from itertools import product
from ..pipeline import config

def signals(p):
    # Adjust only with factors known by previous close. Today's base change excluded.
    scale=p.factor.cumprod()
    c=p.close.where(p.traded).div(scale)
    prev=c.shift(1)*scale.shift(1)
    ma=c.rolling(5,min_periods=5).mean().shift(1)*scale.shift(1)
    o=p.open
    e=__import__(__package__.rsplit(".",1)[0]+".pipeline.panel",fromlist=["universe"]).universe(p,config.PRIMARY).shift(1,fill_value=False)
    gap=o/prev-1
    base=e&(p.factor==1)&o.ge(1000)&p.base.gt(0)&(o/p.base-1).abs().lt(.295)&(o>ma)&gap.gt(0)&gap.lt(.295)
    cross=base&(prev<=ma)
    out={"cross_all":cross,"cross_le3":cross&gap.le(.03),"cross_le5":cross&gap.le(.05),"above_all":base}
    for a,b in ((0,1),(1,3),(3,5),(5,10),(10,29.5)):
        out[f"cross_{a}_{b}"]=cross&gap.gt(a/100)&gap.le(b/100)
    return out,gap

def picks_for(mask,turn):
    out=[]
    for m,t in zip(mask,turn):
        ix=np.flatnonzero(m&np.isfinite(t))
        out.append(ix[np.argsort(-t[ix],kind="stable")[:3]])
    return out

def simulate(dates,codes,picks,o,h,l,c,bp,turn,stop,target,capital=2_000_000):
    cash=float(capital);nav=[cash];logs=[];amb=blocked=0;fees=0.
    for i,day in enumerate(dates):
        equity=cash;positions=[]
        for j in picks[i]:
            j=int(j);price=o[i,j]
            sl=config.slippage(turn[i,j]);unit=price*(1+sl)*(1+config.COMMISSION)
            n=int(max(0,min(cash/unit,equity/3/unit,equity*.005/(price*(stop or .02)))))
            if not n:continue
            cost=n*unit;cash-=cost;fees+=cost-n*price
            positions.append((j,n,cost,sl,price))
        for j,n,cost,sl,price in positions:
            a,b,z=h[i,j],l[i,j],c[i,j]
            valid=np.isfinite([a,b,z,bp[i,j]]).all() and b>0 and z>0 and a>=max(price,z) and b<=min(price,z)
            lowlim=valid and z/bp[i,j]-1<=-.295
            if not valid or lowlim:
                blocked+=1
                # Stress mark only; cannot certify liquidation. Never silently exclude.
                exitpx=min(price,z) if np.isfinite(z) and z>0 else 0.
                reason="invalid_exit_stress"
            else:
                hitlo=stop is not None and b<=price*(1-stop)
                hithi=target is not None and a>=price*(1+target)
                amb+=int(hitlo and hithi)
                if hitlo:exitpx=price*(1-stop);reason="stop"
                elif hithi:exitpx=price*(1+target);reason="target"
                else:exitpx=z;reason="close"
            gross=n*exitpx;proceeds=gross*(1-sl)*(1-config.COMMISSION-config.sell_tax(day))
            fees+=gross-proceeds;cash+=proceeds
            logs.append(dict(date=str(day.date()),code=str(codes[j]),entry=price,exit=exitpx,shares=n,net=proceeds-cost,ret=proceeds/cost-1,reason=reason))
        nav.append(cash)
    x=np.array(nav);p=np.array([v["net"] for v in logs]);ret=np.array([v["ret"] for v in logs]);loss=-p[p<0].sum()
    summary=dict(net_return_pct=100*(cash/capital-1),end_nav=cash,mdd_pct=100*np.min(x/np.maximum.accumulate(x)-1),closed=len(p),win_rate_pct=100*np.mean(p>0) if len(p) else None,average_net_trade_pct=100*ret.mean() if len(p) else None,profit_factor=p[p>0].sum()/loss if loss else None,ambiguous=amb,invalid_exits=blocked,valid_daily_proxy=blocked==0,costs_krw=fees,exit_reasons=pd.Series([v["reason"] for v in logs],dtype=str).value_counts().to_dict())
    return summary,pd.DataFrame(logs),pd.DataFrame({"date":dates,"nav":nav[1:]})

def describe(mask,picks,o,h,l,c,gap):
    allmask=mask&np.isfinite(o)&(o>0)
    selected=np.zeros(mask.shape,bool)
    for i,ix in enumerate(picks):selected[i,ix]=True
    result={}
    for key,m in (("all",allmask),("selected",selected)):
        ok=m&np.isfinite(h)&np.isfinite(l)&np.isfinite(c)&(l>0)&(h>=np.maximum(o,c))&(l<=np.minimum(o,c))
        a=h[ok]/o[ok]-1;b=l[ok]/o[ok]-1;z=c[ok]/o[ok]-1
        result[key]=dict(signals=int(m.sum()),days=int(m.any(1).sum()),observed=int(ok.sum()),mean_gap_pct=100*float(gap[m].mean()) if m.any() else None,mean_close_pct=100*float(z.mean()) if len(z) else None,close_positive_pct=100*float((z>0).mean()) if len(z) else None,up_touch={str(k):100*float((a>=k/100).mean()) if len(a) else None for k in (1,2,3,5)},down_touch={str(k):100*float((b<=-k/100).mean()) if len(b) else None for k in (1,2,3)})
    return result
