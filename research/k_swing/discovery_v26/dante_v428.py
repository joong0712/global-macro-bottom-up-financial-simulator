"""Public-source-inspired proxies, NOT the author's proprietary formulas."""
import numpy as np
from .probability_v46 import selected_indices
from .long_alignment_v426 import filter_first

def patterns(c,o,h,l,v):
    def mean(x,n):return x.rolling(n,min_periods=n).mean()
    def mx(x,n):return x.rolling(n,min_periods=n).max()
    def mn(x,n):return x.rolling(n,min_periods=n).min()
    def anyprev(x,n):return x.shift(1).rolling(n,min_periods=n).max().eq(1)
    def cross(x,y):return (x>y)&(x.shift(1)<=y.shift(1))
    def support(a):return (l>=a*.97)&(l<=a*1.02)&(c>=a)&(c>o)
    def prior_level(event,level,n):return level.where(event).shift(1).ffill(limit=n-1)
    m={n:mean(c,n) for n in (5,15,20,33,60,112,125,224,250,448)}
    vr=v/v.shift(1).rolling(20,min_periods=20).median()
    body=(c/o-1);ret=c/c.shift(1)-1
    bull=c>o
    basehigh=mx(h.shift(1),20);baselow=mn(l.shift(1),20)
    range20=basehigh/baselow-1
    # Known at signal close, previous-only resistance, no future pivots.
    breakout=(c>basehigh)&bull
    concrete=breakout&(range20<=.20)&(vr>=1.3)
    level=prior_level(concrete,basehigh,10)
    concrete_retest=support(level)&(vr<=1.5)
    accumulation=(vr>=2)&(ret>=.04)&bull
    reference=accumulation&(body>=.03)&((c-l)/(h-l).where(h>l)>=.65)
    refmid=prior_level(reference,(c+o)/2,15)
    ref_retest=support(refmid)
    reverse=(m[112]<m[224])&(m[224]<m[448])
    reverse_adapt=(m[60]<m[125])&(m[125]<m[250])
    older_reverse=anyprev(reverse,60)
    # Earlier long-SMA touch accumulation, followed by a price base and break.
    accum_touch=accumulation&(h>=m[112]*.98)
    upper=m[20]+2*c.rolling(20,min_periods=20).std(ddof=0)
    # Band crossing uses the fully observed previous band at both endpoints.
    bb=(c>upper.shift(1))&(c.shift(1)<=upper.shift(1))
    rising_low=mn(l.shift(1),10)>=mn(l.shift(11),10)
    reverse_composite=older_reverse&anyprev(accum_touch,60)&(concrete|anyprev(concrete,20))&bb&rising_low&(vr>=1.3)
    reverse_adapt_composite=anyprev(reverse_adapt,60)&anyprev(accumulation&(h>=m[125]*.98),60)&(concrete|anyprev(concrete,20))&bb&rising_low&(vr>=1.3)
    # Bowl: deep prior drawdown, >=80 sessions below reference in prior120,
    # then close cross or subsequent support at the reference.
    under=(c<m[224]).where(m[224].notna())
    bowlbase=(under.shift(1).rolling(120,min_periods=120).sum()>=80)&(mn((c/m[224]).shift(1),120)<=.80)
    bowl=bowlbase&cross(c,m[224])&(vr>=1.3)
    bowl_retest=anyprev(bowl,20)&support(m[224])&(vr<=1.5)
    # Heel proxy: prior decline, floor, break with strong volume and bullish candle.
    fall=(mn(l.shift(21),40)/mx(h.shift(61),60)<=.80)
    heel=reverse&fall&(range20<=.20)&breakout&(vr>=2)&(body>=.025)
    # Double bottom: disjoint, fully historical 10-session lows, comparable levels.
    a=mn(l.shift(21),10);b=mn(l.shift(1),10);neck=mx(h.shift(11),10)
    double=(b/a-1).abs().le(.035)&(neck/np.maximum(a,b)>=1.05)&(c>neck)&bull
    # Symmetry is only a price recovery proxy, not proprietary time symmetry.
    peak=mx(h.shift(21),40);trough=mn(l.shift(1),20)
    symmetry=(trough/peak<=.80)&cross(c,(peak+trough)/2)&bull
    odori=cross(c,m[5])&(m[5]>=m[5].shift(1))&(m[5].shift(1)<m[5].shift(4))
    gap_odori=(o>m[5].shift(1))&(c.shift(1)<=m[5].shift(1))&(o>c.shift(1))&(c>=o)
    x256=cross(m[5],m[20])&(m[20]<m[60])&(m[5]<m[60])&(c>=m[20])
    x256_support=(m[20]<m[5])&(m[5]<m[60])&anyprev(x256,20)&support(m[20])
    ma112=reverse&cross(c,m[112])&(c<m[224])
    ma224=(m[224]<m[448])&cross(c,m[224])&(c<m[448])
    diving=(m[5]>m[15])&(m[15]>m[33])&(mx(h.shift(1),20)/mn(l.shift(21),40)>=1.15)&(support(m[15])|support(m[33]))
    dead=(m[112]>m[224])&(m[224]>m[448])&(mx(h.shift(1),120)/mn(l.shift(121),120)>=1.5)&(c/mx(h.shift(1),60)<=.85)&(support(m[112])|support(m[224])|support(m[448]))
    stake=anyprev(cross(c,m[224]),20)&support(m[224])
    sangpili=((m[5]<m[224]).where(m[224].notna()).shift(1).rolling(120,min_periods=120).sum()>=100)&cross(c,m[224])&(v/v.shift(1)>=3)&bull
    result={"odori":odori,"gap_odori":gap_odori,"reverse_composite":reverse_composite,
      "reverse_composite_adapted":reverse_adapt_composite,"bowl3_break":bowl,"bowl3_retest":bowl_retest,
      "concrete_break":concrete,"concrete_retest":concrete_retest,"high_heel":heel,
      "256_cross":x256,"256_support":x256_support,"ma_hit112":ma112,"ma_hit224":ma224,
      "diving":diving,"dead":dead,"stake":stake,"accumulation_candle":accumulation,
      "reference_candle":reference,"reference_retest":ref_retest,"double_bottom":double,
      "sangpili":sangpili,"price_symmetry_proxy":symmetry}
    # All signals require positive, coherent current OHLCV.
    valid=c.gt(0)&o.gt(0)&l.gt(0)&h.ge(np.maximum(c,o))&l.le(np.minimum(c,o))&v.gt(0)
    result={k:(x&valid).fillna(False) for k,x in result.items()}
    count=sum(x.astype("int16") for x in result.values())
    result["any_pattern"]=count>=1;result["two_patterns"]=count>=2
    result["generic_break20"]=breakout&valid
    return result

def standalone(turn,high,e,mask):
    result=[]
    for t,p,m,z in zip(turn,high,e,mask):
        budget=len(selected_indices(p,m,.01)) if m.sum()>=100 else 0
        ix=np.flatnonzero(m&z&np.isfinite(t))
        result.append(ix[np.argsort(-t[ix],kind="stable")[:budget]])
    return result
