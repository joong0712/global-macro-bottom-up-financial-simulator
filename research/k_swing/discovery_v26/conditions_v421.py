"""Predefined technical events, not orders or a trading strategy."""
import numpy as np
from itertools import combinations
from .winner_v39 import p_two
from .repair_v411 import fit_offset
from .technical_v420 import corrected,ranking

def conditions(cl,hi,lo,v):
    def mean(a,n):return a.rolling(n,min_periods=n).mean()
    def mx(a,n):return a.rolling(n,min_periods=n).max()
    def mn(a,n):return a.rolling(n,min_periods=n).min()
    def div(a,b):return a/b.where(b>0)
    def ema(a,n):return a.ewm(span=n,min_periods=n,adjust=False,ignore_na=False).mean()
    def wild(a):return a.ewm(alpha=1/14,min_periods=14,adjust=False,ignore_na=False).mean()
    def emit(group,name,flag,*deps):
        ok=cl.notna()
        for a in deps:ok=ok&np.isfinite(a)
        return group,name,flag.astype(np.float32).where(ok)
    def cross(group,name,z,level=0):
        return emit(group,name,(z>level)&(z.shift(1)<=level),z,z.shift(1))
    def mid(n):return (mx(hi,n)+mn(lo,n))/2
    t=mid(9);k=mid(26);a=((t+k)/2).shift(26);b=mid(52).shift(26)
    top=np.maximum(a,b);bottom=np.minimum(a,b);th=div(top-bottom,cl)
    yield cross("ichimoku","cloud_break",cl-top)
    yield cross("ichimoku","tenkan_cross",t-k)
    yield cross("ichimoku","cloud_twist",a-b)
    yield emit("ichimoku","thin_cloud_above",(th<.02)&(cl>top),th,top)
    yield emit("ichimoku","cloud_thinning",(th<th.shift(5)*.7)&(cl>bottom),th,th.shift(5),bottom)
    yield emit("ichimoku","cloud_support",(lo<=top)&(cl>top)&(cl.shift(1)>top.shift(1)),lo,top,cl.shift(1),top.shift(1))
    ma={n:mean(cl,n) for n in (5,20,60,120,200)}
    for n in (20,60,120,200):yield cross("sma","close_cross_"+str(n),cl-ma[n])
    yield cross("sma","sma5_20_cross",ma[5]-ma[20])
    yield cross("sma","sma20_60_cross",ma[20]-ma[60])
    yield emit("sma","aligned",(ma[5]>ma[20])&(ma[20]>ma[60])&(ma[60]>ma[120]),*[ma[n] for n in (5,20,60,120)])
    spread=div(np.maximum(ma[5],np.maximum(ma[20],ma[60]))-np.minimum(ma[5],np.minimum(ma[20],ma[60])),cl)
    yield emit("sma","converged_break",(spread.shift(1)<.03)&(cl>ma[20])&(cl.shift(1)<=ma[20].shift(1)),spread.shift(1),ma[20],cl.shift(1),ma[20].shift(1))
    for n in (20,60):
        yield emit("sma","rising_"+str(n),(ma[n]>ma[n].shift(5))&(cl>ma[n]),ma[n],ma[n].shift(5))
    ch=cl.diff();g=wild(ch.clip(lower=0));l=wild(-ch.clip(upper=0));rsi=100*div(g,g+l);rsi=rsi.mask((g==0)&(l==0),50)
    for lev in (30,40,50,60,70):yield cross("rsi","rsi_cross_"+str(lev),rsi,lev)
    yield emit("rsi","rsi_rise3",(rsi-rsi.shift(3)>=10)&(rsi<70),rsi,rsi.shift(3))
    p0=mn(cl,5);p1=mn(cl.shift(5),5);r0=mn(rsi,5);r1=mn(rsi.shift(5),5)
    yield emit("rsi","rsi_divergence_proxy",(p0<p1)&(r0>r1+3)&(ch>0),p0,p1,r0,r1,ch)
    mac=ema(cl,12)-ema(cl,26);hist=mac-ema(mac,9);hn=div(hist,cl)
    yield cross("macd","macd_signal_cross",hist)
    yield cross("macd","macd_zero_cross",mac)
    yield emit("macd","hist_rising3",(hn>hn.shift(1))&(hn.shift(1)>hn.shift(2))&(hn.shift(2)>hn.shift(3)),hn,hn.shift(1),hn.shift(2),hn.shift(3))
    yield emit("macd","hist_accel",(hn-hn.shift(1)>hn.shift(1)-hn.shift(2))&(hn>hn.shift(1)),hn,hn.shift(1),hn.shift(2))
    u=hi.diff();d=-lo.diff();valid=u.notna()&d.notna()&cl.shift(1).notna()
    tr=np.maximum(hi-lo,np.maximum((hi-cl.shift(1)).abs(),(lo-cl.shift(1)).abs())).where(valid)
    pdi=100*div(wild(u.where((u>d)&(u>0),0).where(valid)),wild(tr))
    mdi=100*div(wild(d.where((d>u)&(d>0),0).where(valid)),wild(tr))
    dx=100*div((pdi-mdi).abs(),pdi+mdi);dx=dx.mask((pdi==0)&(mdi==0),0);adx=wild(dx)
    yield cross("dmi","di_cross",pdi-mdi)
    yield emit("dmi","adx_rising_bull",(pdi>mdi)&(adx>20)&(adx>adx.shift(3)),pdi,mdi,adx,adx.shift(3))
    yield emit("dmi","adx_cross25_bull",(pdi>mdi)&(adx>25)&(adx.shift(1)<=25),pdi,mdi,adx,adx.shift(1))
    obv=div((np.sign(ch)*v).rolling(20,min_periods=20).sum(),v.rolling(20,min_periods=20).sum())
    yield cross("obv","obv_zero_cross",obv)
    yield emit("obv","obv_new20",obv>mx(obv.shift(1),20),obv,mx(obv.shift(1),20))
    r5=np.log(div(cl,cl.shift(5)))
    yield emit("obv","obv_flat_price",(r5.abs()<.02)&(obv-obv.shift(5)>.1),r5,obv,obv.shift(5))
    yield emit("obv","obv_divergence_proxy",(p0<p1)&(mn(obv,5)>mn(obv.shift(5),5)+.05),p0,p1,mn(obv,5),mn(obv.shift(5),5))
    loc=div(2*cl-hi-lo,hi-lo);loc=loc.mask((hi==lo)&(cl==hi)&(cl>0),0)
    cmf=div((loc*v).rolling(20,min_periods=20).sum(),v.rolling(20,min_periods=20).sum())
    yield cross("cmf","cmf_zero_cross",cmf)
    yield cross("cmf","cmf_cross005",cmf,.05)
    yield emit("cmf","cmf_rise",(cmf>0)&(cmf-cmf.shift(5)>.1),cmf,cmf.shift(5))
    sd=cl.rolling(20,min_periods=20).std(ddof=0);width=div(4*sd,ma[20]);upper=ma[20]+2*sd
    yield cross("bollinger","bb_upper_break",cl-upper)
    ref=width.shift(1).rolling(60,min_periods=60).quantile(.2)
    squeeze=width.shift(1)<=ref
    yield emit("bollinger","bb_squeeze",squeeze,width.shift(1),ref)
    yield emit("bollinger","bb_squeeze_expand",squeeze&(width>1.1*width.shift(1))&(cl>ma[20]),width,width.shift(1),ref,ma[20])
    yield emit("bollinger","bb_squeeze_break",squeeze&(cl>upper)&(cl.shift(1)<=upper.shift(1)),width.shift(1),ref,upper,upper.shift(1),cl.shift(1))
    vr=div(v,v.shift(1).rolling(20,min_periods=20).median())
    for level in (1.5,2.,3.):
        yield emit("volume","vol_up_"+str(level),(vr>=level)&(ch>0),vr,ch)
    dry=div(mean(v.shift(1),5),mean(v.shift(6),20))
    yield emit("volume","dry_then_shock",(dry<.7)&(vr>=2)&(ch>0),dry,vr,ch)
    yield emit("volume","volume_price_break",(vr>=2)&(cl>mx(hi.shift(1),20)),vr,mx(hi.shift(1),20))

def bins(p,top):
    out=np.full(top.shape,-1,np.int8)
    for i,(a,m) in enumerate(zip(p,top)):
        ix=np.flatnonzero(m);ix=ix[np.argsort(-a[ix],kind="stable")]
        if len(ix):out[i,ix]=np.minimum(4,5*np.arange(len(ix))//len(ix))
    return out

def matched(rule,p,y,d,top,group=None):
    """Equal-date matched risk difference, same score quintile within top20."""
    if group is None:group=bins(p,top)
    daily=np.full((len(y),4),np.nan);nmatch=0;trigger=observed=known=0
    raw=np.zeros(4);raw_n=0;matched_hit=np.full_like(daily,np.nan);matched_control=np.full_like(daily,np.nan)
    for i,(a,u,v,m,g) in enumerate(zip(rule,y,d,top,group)):
        z=m&np.isfinite(a);hit=z&(a==1)
        known+=int(z.sum());trigger+=int(hit.sum())
        ok=z&np.isfinite(u)&np.isfinite(v);h=ok&hit;observed+=int(h.sum())
        evt=np.column_stack([u,v,u*(1-v),(1-u)*v])
        if h.any():raw+=evt[h].sum(0);raw_n+=int(h.sum())
        accum=np.zeros(4);ah=np.zeros(4);ac=np.zeros(4);n=0
        for j in range(5):
            t=h&(g==j);c=ok&(a==0)&(g==j)
            if t.sum()<2 or c.sum()<2:continue
            nn=int(t.sum());aa=evt[t].mean(0);bb=evt[c].mean(0);accum+=nn*(aa-bb);ah+=nn*aa;ac+=nn*bb;n+=nn
        if n:daily[i]=accum/n;matched_hit[i]=ah/n;matched_control[i]=ac/n;nmatch+=n
    ok=np.isfinite(daily[:,0]);halves=[daily[:len(y)//2],daily[len(y)//2:]]
    hm=[float(np.nanmean(a[:,0])) if np.isfinite(a[:,0]).any() else None for a in halves]
    hd=[int(np.isfinite(a[:,0]).sum()) for a in halves]
    avg=np.nanmean(daily,axis=0) if ok.any() else [None]*4
    return dict(known=known,trigger=trigger,observed=observed,matched=nmatch,days=int(ok.sum()),coverage=observed/trigger if trigger else None,raw_rates=(raw/raw_n).tolist() if raw_n else [None]*4,matched_trigger_rates=np.mean(matched_hit[ok],axis=0).tolist() if ok.any() else [None]*4,matched_control_rates=np.mean(matched_control[ok],axis=0).tolist() if ok.any() else [None]*4,delta=list(avg),halves=hm,half_days=hd,p=p_two(daily[:,0]))

def conjunction(a,b):
    return np.where(np.isfinite(a)&np.isfinite(b),((a==1)&(b==1)).astype(np.float32),np.nan)

def passes(a):
    return a["days"]>=100 and min(a["half_days"])>=40 and a["matched"]>=200 and a["delta"][0]>=.01 and min(a["halves"])>0 and a["delta"][3]<=.005

def select(x,p,y,d,top,names,groups):
    g=bins(p,top);stats={k:matched(x[...,j],p,y,d,top,g) for j,k in enumerate(names)}
    ids=sorted((j for j,k in enumerate(names) if passes(stats[k])),key=lambda j:(-stats[names[j]]["delta"][0],names[j]))[:6]
    pairs={}
    for i,j in combinations(ids,2):
        if groups[i]==groups[j]:continue
        pairs[(i,j)]=matched(conjunction(x[...,i],x[...,j]),p,y,d,top,g)
    chosen=sorted((ij for ij,a in pairs.items() if passes(a)),key=lambda ij:(-pairs[ij]["delta"][0],tuple(names[j] for j in ij)))[:3]
    return ids,chosen,stats,pairs

def design(x,terms):
    arr=[]
    for term in terms:
        a=x[...,term[0]] if len(term)==1 else conjunction(x[...,term[0]],x[...,term[1]])
        arr.extend([np.nan_to_num(a,nan=0),~np.isfinite(a)])
    return np.stack(arr,axis=-1).astype(np.float32)
