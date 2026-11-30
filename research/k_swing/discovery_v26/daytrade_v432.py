"""Opening print proxies, not intraday execution proof."""
import numpy as np
import pandas as pd
from ..pipeline import config,panel

def masks(p):
    f=p.factor.cumprod();c=p.close.where(p.traded).div(f);h=p.high.div(f);l=p.low.div(f);o=p.open.div(f)
    prev=c.shift(1);ma5=c.rolling(5,min_periods=5).mean().shift(1);ma20=c.rolling(20,min_periods=20).mean().shift(1)
    e=panel.universe(p,config.PRIMARY).shift(1,fill_value=False)
    gap=o/prev-1;ret=c/c.shift(1)-1
    valid=e&p.factor.eq(1)&p.open.ge(1000)&p.base.gt(0)&(p.open/p.base-1).abs().lt(.295)&np.isfinite(gap)
    odori=(prev<=ma5)&(o>ma5)&gap.gt(0)
    vol=p.volume.mul(f);vr=vol.shift(1)/vol.shift(2).rolling(20,min_periods=20).median()
    prior_range=(h-l)/c
    compression=prior_range.shift(1).rolling(5,min_periods=5).mean()<=prior_range.shift(6).rolling(20,min_periods=20).mean()*.7
    high20=h.shift(1).rolling(20,min_periods=20).max()
    mild=gap.gt(0)&gap.le(.03)
    lowgap=gap.ge(-.03)&gap.lt(0)
    result={
      "odori_all":odori,"odori_small":odori&gap.le(.01),
      "odori_trend":odori&ma5.ge(ma5.shift(3))&ma5.ge(ma20),
      "odori_volume":odori&vr.ge(1.5),
      "odori_near_ma":odori&(o/ma5-1).le(.01),
      "gap_up":gap.gt(.01)&gap.le(.05),
      "gap_down":lowgap,
      "deep_gap_down":gap.ge(-.07)&gap.lt(-.03),
      "prior_high_break":mild&o.gt(h.shift(1)),
      "high20_break":mild&o.gt(high20),
      "compression_break":compression&mild&o.gt(h.shift(1)),
      "volume_continuation":vr.ge(2)&ret.shift(1).ge(.03)&mild,
      "red_reversal":ret.shift(1).le(-.03)&lowgap,
      "strength_continuation":ret.shift(1).ge(.05)&mild,
      "pullback":ma5.gt(ma20)&prev.lt(ma5)&lowgap,
      "flat_control":gap.abs().le(.0025),
      "all_control":valid}
    return {k:(v&valid).fillna(False) for k,v in result.items()},gap

def select(mask,turn,slots):
    out=[]
    for m,t in zip(mask,turn):
        ix=np.flatnonzero(m&np.isfinite(t))
        out.append(ix[np.argsort(-t[ix],kind="stable")[:slots]])
    return out

def simulate(dates,codes,picks,o,h,l,c,bp,turn,stop,target,capital=2_000_000,slots=3,order="stop_first"):
    cash=float(capital);nav=[cash];logs=[];amb=blocked=0;fees=0.
    for i,day in enumerate(dates):
        equity=cash;positions=[]
        for j in picks[i]:
            j=int(j);price=o[i,j]
            sl=config.slippage(turn[i,j]);unit=price*(1+sl)*(1+config.COMMISSION)
            n=int(max(0,min(cash/unit,equity/slots/unit,equity*.005/(price*(stop or .02)))))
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
                if hitlo and not (hithi and order=="target_first"):exitpx=price*(1-stop);reason="stop"
                elif hithi:exitpx=price*(1+target);reason="target"
                else:exitpx=z;reason="close"
            gross=n*exitpx;proceeds=gross*(1-sl)*(1-config.COMMISSION-config.sell_tax(day))
            fees+=gross-proceeds;cash+=proceeds
            logs.append(dict(date=str(day.date()),code=str(codes[j]),entry=price,exit=exitpx,shares=n,net=proceeds-cost,ret=proceeds/cost-1,reason=reason))
        nav.append(cash)
    x=np.array(nav);p=np.array([v["net"] for v in logs]);ret=np.array([v["ret"] for v in logs]);loss=-p[p<0].sum()
    dr=x[1:]/x[:-1]-1;active=pd.Series([v['date'] for v in logs],dtype=str).unique();act=np.array([str(d.date()) in active for d in dates]);summary=dict(active_days=int(act.sum()),goal3_days=int((dr>=.03).sum()),goal3_pct_all=100*float((dr>=.03).mean()),goal3_pct_active=100*float((dr[act]>=.03).mean()) if act.any() else None,loss1_days=int((dr<=-.01).sum()),loss2_days=int((dr<=-.02).sum()),mean_daily_pct=100*float(dr.mean()),worst_daily_pct=100*float(dr.min()),best_daily_pct=100*float(dr.max()),net_return_pct=100*(cash/capital-1),end_nav=cash,mdd_pct=100*np.min(x/np.maximum.accumulate(x)-1),closed=len(p),win_rate_pct=100*np.mean(p>0) if len(p) else None,average_net_trade_pct=100*ret.mean() if len(p) else None,profit_factor=p[p>0].sum()/loss if loss else None,ambiguous=amb,invalid_exits=blocked,valid_daily_proxy=blocked==0,costs_krw=fees,exit_reasons=pd.Series([v["reason"] for v in logs],dtype=str).value_counts().to_dict())
    return summary,pd.DataFrame(logs),pd.DataFrame({"date":dates,"nav":nav[1:]})

