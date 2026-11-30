"""Causal prior-window range proxies and Fibonacci versus nearby ratio controls."""
import numpy as np
from .grid_v422 import stats,qualify,join

LENGTHS=(10,20,40)
RATIOS={
    "rebound":((.236,.382,.5,.618,.786),(.2,.35,.55,.65,.82)),
    "reclaim":((.236,.382,.5,.618,.786),(.2,.35,.55,.65,.82)),
    "extension2":((1.272,1.618,2.618),(1.3,1.7,2.7)),
    "extension3":((1.,1.272,1.618),(1.1,1.3,1.7))}
FIB_VALUES={f"{family}_{rule}":[list(LENGTHS),list(values[k])] for rule,values in RATIOS.items() for k,family in enumerate(("fib","placebo"))}

def anchors(hi,lo,n,three=False):
    a=lo.shift(n+1+(n if three else 0)).rolling(n,min_periods=n).min()
    b=hi.shift(1+(n if three else 0)).rolling(n,min_periods=n).max()
    c=lo.shift(1).rolling(n,min_periods=n).min() if three else None
    return a,b,c

def fib_grid(cl,hi,lo):
    prev=cl.shift(1)
    for i,n in enumerate(LENGTHS):
        a,b,_=anchors(hi,lo,n);r=b-a
        a3,b3,c3=anchors(hi,lo,n,True);r3=b3-a3
        valid=(a>0)&(b>=1.05*a)
        valid3=(a3>0)&(b3>=1.05*a3)&(c3>a3)&(c3<b3)
        for rule,values in RATIOS.items():
            for k,family in enumerate(("fib","placebo")):
                sub=family+"_"+rule
                for j,ratio in enumerate(values[k]):
                    if rule=="extension3":
                        level=c3+ratio*r3
                        known=np.isfinite(a3)&np.isfinite(b3)&np.isfinite(c3)
                        flag=valid3&(prev<=level)&(cl>level)
                    else:
                        level=b-ratio*r if rule in ("rebound","reclaim") else a+ratio*r
                        known=np.isfinite(a)&np.isfinite(b)
                        if rule=="rebound":
                            known=known&np.isfinite(lo)
                            flag=valid&((lo-level).abs()<=.025*r)&(cl>level)&(cl>prev)
                        else:flag=valid&(prev<=level)&(cl>level)
                    known=known&np.isfinite(cl)&np.isfinite(prev)
                    yield family,sub,(i,j),f"{sub}:{i}:{j}",flag.astype(np.int8).where(known,-1).astype(np.int8)

def select_ratio(a,c,meta,dis,val,indices):
    """Discovery best per rule type; confirmation of those frozen choices only."""
    ds={j:stats(a[:,j],c,dis) for j in indices}
    vs={j:stats(a[:,j],c,val) for j in indices}
    tab={};best={}
    for j in indices:
        m=meta[j]
        near=[k for k in indices if meta[k]["sub"]==m["sub"] and sum(abs(x-y) for x,y in zip(meta[k]["coord"],m["coord"]))==1]
        usable=[ds[k]["delta"][0] for k in near if ds[k]["days"]>=45 and ds[k]["matched"]>=100]
        stable=bool(usable and len(usable)>=max(1,(len(near)+1)//2) and np.median(usable)>0 and np.mean(np.asarray(usable)>0)>=.5)
        tab[m["name"]]=dict(discovery=ds[j],confirmation=vs[j],stable=stable,neighbor_uplifts=usable)
        if stable and qualify(ds[j],True):
            key=m["sub"]
            if key not in best or ds[j]["delta"][0]>ds[best[key]]["delta"][0]:best[key]=j
    short=sorted(best.values(),key=lambda j:(-ds[j]["delta"][0],meta[j]["name"]))
    return [(j,) for j in short if qualify(vs[j],False)],tab,short

def cross_pairs(a,c,meta,dis,val,fib,conv):
    """Fixed cross-family candidates; choose on discovery only."""
    chosen=[];tab={}
    for f in fib:
        candidates=[]
        for j in conv:
            ids=(f[0],j)
            z=join(a,ids);d=stats(z,c,dis,False);v=stats(z,c,val,False)
            key="+".join(meta[k]["name"] for k in ids)
            tab[key]=dict(discovery=d,confirmation=v)
            if qualify(d,True):candidates.append((ids,d["delta"][0],v))
        candidates.sort(key=lambda t:(-t[1],t[0]))
        if candidates and qualify(candidates[0][2],False):chosen.append(candidates[0])
    chosen.sort(key=lambda t:(-t[1],t[0]))
    return [t[0] for t in chosen[:3]],tab
