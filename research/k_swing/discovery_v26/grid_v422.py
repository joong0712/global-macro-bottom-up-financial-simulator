"""Fixed technical grid with causal history and nested discovery/confirmation."""
import numpy as np
from itertools import combinations
from scipy.special import expit,logit
from .conditions_v421 import bins
from .winner_v39 import p_two
from .repair_v411 import fit_offset,daily_brier
from .technical_v420 import ranking
from .direction_policy_v417 import daily_events

def grid(cl,hi,lo,v):
    def mean(a,n):return a.rolling(n,min_periods=n).mean()
    def mx(a,n):return a.rolling(n,min_periods=n).max()
    def mn(a,n):return a.rolling(n,min_periods=n).min()
    def div(a,b):return a/b.where(b>0)
    def ema(a,n):return a.ewm(span=n,min_periods=n,adjust=False,ignore_na=False).mean()
    def wild(a):return a.ewm(alpha=1/14,min_periods=14,adjust=False,ignore_na=False).mean()
    def emit(family,sub,coord,flag,*deps):
        ok=cl.notna()
        for a in deps:ok=ok&np.isfinite(a)
        name=sub+":"+":".join(map(str,coord))
        return family,sub,tuple(coord),name,flag.astype(np.int8).where(ok,-1).astype(np.int8)
    def cross(f,s,c,z,lev=0):
        return emit(f,s,c,(z>lev)&(z.shift(1)<=lev),z,z.shift(1))
    ma={n:mean(cl,n) for n in (5,10,20,40,60,120,200,250)}
    sd=cl.rolling(20,min_periods=20).std(ddof=0);width=div(4*sd,ma[20]);upper=ma[20]+2*sd
    refs={q:width.shift(1).rolling(60,min_periods=60).quantile(q) for q in (.05,.1,.2,.3)}
    for i,q in enumerate(refs):
        ref=refs[q];sq=width.shift(1)<=ref
        for j,ex in enumerate((.05,.1,.15,.2,.3)):
            yield emit("bollinger","bb_expand",(i,j),sq&(width>width.shift(1)*(1+ex))&(cl>ma[20]),width,width.shift(1),ref,ma[20])
    vr=div(v,v.shift(1).rolling(20,min_periods=20).median())
    highs={n:mx(hi.shift(1),n) for n in (10,20,40,60,120)}
    for i,z in enumerate((1.5,2,3,4,5)):
        for j,n in enumerate(highs):
            yield emit("volume","volume_break",(i,j),(vr>=z)&(cl>highs[n]),vr,highs[n])
    ch=cl.diff();g=wild(ch.clip(lower=0));l=wild(-ch.clip(upper=0));rsi=100*div(g,g+l);rsi=rsi.mask((g==0)&(l==0),50)
    for i,lev in enumerate((50,55,60,65,70,75,80)):yield cross("rsi","rsi_cross",(i,),rsi,lev)
    loc=div(2*cl-hi-lo,hi-lo);loc=loc.mask((hi==lo)&(cl==hi)&(cl>0),0)
    cmf=div((loc*v).rolling(20,min_periods=20).sum(),v.rolling(20,min_periods=20).sum())
    for i,lev in enumerate((0,.025,.05,.1,.15,.2)):yield cross("cmf","cmf_cross",(i,),cmf,lev)
    for i,(a,b,c) in enumerate(((8,17,5),(12,26,9),(19,39,9))):
        mac=ema(cl,a)-ema(cl,b)
        yield cross("macd","macd_zero",(i,),mac)
        yield cross("macd","macd_signal",(i,),mac-ema(mac,c))
    for i,n in enumerate(ma):yield cross("sma","sma_close",(i,),cl-ma[n])
    spread=div(np.maximum(ma[5],np.maximum(ma[20],ma[60]))-np.minimum(ma[5],np.minimum(ma[20],ma[60])),cl)
    for i,z in enumerate((.01,.02,.03,.05)):
        yield emit("sma","sma_converge",(i,),(spread.shift(1)<z)&(cl>ma[20])&(cl.shift(1)<=ma[20].shift(1)),spread.shift(1),ma[20],cl.shift(1),ma[20].shift(1))
    def mid(n):return (mx(hi,n)+mn(lo,n))/2
    for i,(a,b,c) in enumerate(((7,22,44),(9,26,52),(12,30,60))):
        sa=((mid(a)+mid(b))/2).shift(b);sb=mid(c).shift(b);top=np.maximum(sa,sb);th=div((sa-sb).abs(),cl)
        yield cross("ichimoku","cloud_cross",(i,),cl-top)
        for j,z in enumerate((.01,.02,.03)):
            yield emit("ichimoku","cloud_thin",(i,j),(th<z)&(cl>top),th,top)
    u=hi.diff();d=-lo.diff();valid=u.notna()&d.notna()&cl.shift(1).notna()
    tr=np.maximum(hi-lo,np.maximum((hi-cl.shift(1)).abs(),(lo-cl.shift(1)).abs())).where(valid)
    pdi=100*div(wild(u.where((u>d)&(u>0),0).where(valid)),wild(tr))
    mdi=100*div(wild(d.where((d>u)&(d>0),0).where(valid)),wild(tr))
    dx=100*div((pdi-mdi).abs(),pdi+mdi);dx=dx.mask((pdi==0)&(mdi==0),0);adx=wild(dx)
    for i,z in enumerate((15,20,25,30,35,40)):
        yield emit("dmi","adx_bull",(i,),(pdi>mdi)&(adx>z)&(adx>adx.shift(3)),pdi,mdi,adx,adx.shift(3))
    sq=(width<=refs[.2]).astype(float).where(width.notna()&refs[.2].notna())
    sh=(vr>=2).astype(float).where(vr.notna())
    cc=((cmf>.05)&(cmf.shift(1)<=.05)).astype(float).where(cmf.notna()&cmf.shift(1).notna())
    br=cl>highs[20]
    for i,n in enumerate((3,5,10)):
        s=mx(sq.shift(1),n)
        yield emit("sequence","squeeze_then_break",(i,),(s==1)&br,s,highs[20])
    for i,n in enumerate((1,3,5)):
        s=mx(sh.shift(1),n)
        yield emit("sequence","shock_then_break",(i,),(s==1)&br,s,highs[20])
    early=mx(sq.shift(4),7);late=mx(sh.shift(1),3)
    yield emit("sequence","ordered",(0,),(early==1)&(late==1)&br,early,late,highs[20])
    early2=mx(sh.shift(4),7);late2=mx(sq.shift(1),3)
    yield emit("sequence","ordered",(1,),(early2==1)&(late2==1)&br,early2,late2,highs[20])
    s=mx(cc.shift(1),5)
    yield emit("sequence","cmf_then_break",(0,),(s==1)&br,s,highs[20])

GRID_VALUES={"bb_expand":[[.05,.1,.2,.3],[.05,.1,.15,.2,.3]],"volume_break":[[1.5,2,3,4,5],[10,20,40,60,120]],"rsi_cross":[[50,55,60,65,70,75,80]],"cmf_cross":[[0,.025,.05,.1,.15,.2]],"macd_zero":[[[8,17,5],[12,26,9],[19,39,9]]],"macd_signal":[[[8,17,5],[12,26,9],[19,39,9]]],"sma_close":[[5,10,20,40,60,120,200,250]],"sma_converge":[[.01,.02,.03,.05]],"cloud_cross":[[[7,22,44],[9,26,52],[12,30,60]]],"cloud_thin":[[[7,22,44],[9,26,52],[12,30,60]],[.01,.02,.03]],"adx_bull":[[15,20,25,30,35,40]],"squeeze_then_break":[[3,5,10]],"shock_then_break":[[1,3,5]],"ordered":[["squeeze_then_shock","shock_then_squeeze"]],"cmf_then_break":[[5]]}

def compact(p,y,d,top):
    """Compact candidate cohort; known future labels used only in descriptive evaluation."""
    day,col=np.nonzero(top);g=bins(p,top)[day,col]
    u=y[day,col];v=d[day,col]
    return dict(day=day,col=col,key=day*5+g,events=np.stack([u,v,u*(1-v),(1-u)*v],axis=1),length=len(y),p=p[day,col])

def block_interval(a):
    if np.isfinite(a).sum()<30:return [None,None]
    rng=np.random.default_rng(20261130);n=len(a)
    starts=rng.integers(0,n,size=(1000,int(np.ceil(n/20))))
    idx=((starts[:,:,None]+np.arange(20))%n).reshape(1000,-1)[:,:n]
    z=a[idx];count=np.isfinite(z).sum(1)
    b=np.divide(np.nansum(z,axis=1),count,out=np.full(1000,np.nan),where=count>0)
    return np.nanquantile(b,[.025,.975]).tolist()

def stats(a,c,dates=None,interval=True):
    n=c["length"];day=c["day"];key=c["key"];ev=c["events"]
    active=np.ones(len(a),bool) if dates is None else dates[day]
    valid=active&(a>=0)&np.isfinite(ev).all(1)
    h=valid&(a==1);z=valid&(a==0)
    def count(m,w=None):return np.bincount(key[m],weights=None if w is None else w[m],minlength=n*5)
    nh=count(h);nz=count(z);ok=(nh>=2)&(nz>=2);w=np.where(ok,nh,0);dn=w.reshape(n,5).sum(1)
    rates=[];controls=[]
    for j in range(4):
        a1=count(h,ev[:,j]);a0=count(z,ev[:,j])
        b0=np.divide(a0,nz,out=np.zeros(n*5),where=nz>0)
        rates.append(np.divide(np.where(ok,a1,0).reshape(n,5).sum(1),dn,out=np.full(n,np.nan),where=dn>0))
        controls.append(np.divide((w*b0).reshape(n,5).sum(1),dn,out=np.full(n,np.nan),where=dn>0))
    ra=np.stack(rates,1);co=np.stack(controls,1);delta=ra-co;good=dn>0
    return dict(days=int(good.sum()),matched=int(w.sum()),trigger=int((active&(a==1)).sum()),observed=int(h.sum()),known=int((active&(a>=0)).sum()),hit=ra[good].mean(0).tolist() if good.any() else [None]*4,control=co[good].mean(0).tolist() if good.any() else [None]*4,delta=delta[good].mean(0).tolist() if good.any() else [None]*4,ci=block_interval(delta[:,0]) if interval else [None,None])

def qualify(s,discovery):
    return s["days"]>=(45 if discovery else 30) and s["matched"]>=100 and s["delta"][0]>=(.01 if discovery else 0.0000001) and s["delta"][3]<=.01

def join(a,ids):
    z=a[...,list(ids)];return np.where((z<0).any(-1),-1,(z==1).all(-1)).astype(np.int8)

def choose(a,c,meta,dis,val):
    ds=[stats(a[:,j],c,dis) for j in range(len(meta))]
    vs=[stats(a[:,j],c,val) for j in range(len(meta))]
    table={};eligible=[]
    for j,m in enumerate(meta):
        neighbors=[i for i,k in enumerate(meta) if k["sub"]==m["sub"] and len(k["coord"])==len(m["coord"]) and sum(abs(x-y) for x,y in zip(k["coord"],m["coord"]))==1]
        near=[ds[i]["delta"][0] for i in neighbors if ds[i]["days"]>=45 and ds[i]["matched"]>=100]
        stable=not neighbors or (len(near)>=max(1,(len(neighbors)+1)//2) and np.median(near)>0 and np.mean(np.asarray(near)>0)>=.5)
        table[m["name"]]=dict(discovery=ds[j],confirmation=vs[j],neighbors=neighbors,neighbor_uplifts=near,stable=bool(stable))
        if stable and qualify(ds[j],True):eligible.append(j)
    order=sorted(eligible,key=lambda j:(-ds[j]["delta"][0],meta[j]["name"]))
    short=[];seen=set()
    for j in order:
        if meta[j]["family"] in seen:continue
        seen.add(meta[j]["family"]);short.append(j)
        if len(short)>=8:break
    singles=[(j,) for j in short if qualify(vs[j],False)]
    pairs=[];pair_table={}
    for n in (2,3,4):
        candidates=[]
        for ids in combinations(short,n):
            z=join(a,ids);d=stats(z,c,dis,False);v=stats(z,c,val,False)
            key="+".join(meta[j]["name"] for j in ids)
            pair_table[key]=dict(discovery=d,confirmation=v)
            if qualify(d,True):candidates.append((ids,d["delta"][0],v))
        candidates.sort(key=lambda x:(-x[1],x[0]))
        if candidates and qualify(candidates[0][2],False):pairs.append(candidates[0][0])
    return singles,pairs,table,pair_table,short

def design(a,terms,regime=None):
    xs=[]
    for ids in terms:
        z=join(a,ids);xs.extend([(z==1).astype(np.float32),(z<0).astype(np.float32)])
    x=np.stack(xs,axis=-1)
    if regime is None:return x
    return np.concatenate([x]+[x*(regime==j)[:,None,None] for j in (-1,1)],axis=-1)

def correct(p,x,e,top,beta,amp):
    out=p.copy();out[top]=expit(logit(np.clip(p[top],1e-9,1-1e-9))+amp*np.clip(x[top]@beta[1:],-.5,.5))
    if not np.array_equal(np.isfinite(out),e):raise ValueError("coverage")
    return out

def tune(p,x,y,d,e,top,dis,val,min_names,frac):
    beta,info=fit_offset(p[dis],y[dis],top[dis],x[dis],5)
    if beta is None:return .5,dict(reason="INSUFFICIENT_DISCOVERY_FIT",fit=info)
    # use full calendar, then validation slice; no label access beyond correction year
    base,_=daily_events(p[val],y[val],d[val],e[val],min_names,frac)
    b=daily_brier(p[val],y[val],e[val],min_names);best=0.;chosen=.5;out={}
    for amp in (.25,.5,1.):
        q=correct(p[val],x[val],e[val],top[val],beta,amp)
        z,_=daily_events(ranking(q,e[val],top[val]),y[val],d[val],e[val],min_names,frac)
        delta=z-base;bd=daily_brier(q,y[val],e[val],min_names)-b
        n=int(np.isfinite(delta[:,0]).sum());gain=float(np.nanmean(delta[:,0])) if n else None
        dn=float(np.nanmean(delta[:,3])) if n else None;bl=float(np.nanmean(bd)) if np.isfinite(bd).any() else None
        out[str(amp)]=dict(days=n,gain=gain,down_only=dn,brier=bl)
        if n>=60 and gain>best and dn<=.005 and bl is not None and bl<=.0002:best=gain;chosen=amp
    return chosen,out
