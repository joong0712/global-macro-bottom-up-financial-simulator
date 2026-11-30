"""Literature-inspired greedy sparse pool, not a reproduction of AlphaGen or PySR."""
import numpy as np
from scipy.stats import rankdata
from .candidate_study import rank_ic

def centered_rank(a,e):
    out=np.full(a.shape,np.nan)
    for i,(z,m) in enumerate(zip(a,e)):
        ok=m&np.isfinite(z)
        if ok.any():out[i,ok]=rankdata(z[ok])/ok.sum()-.5
    return out

def library(x,e,names):
    if x.shape[-1]!=24 or len(names)!=24:raise ValueError("Feature schema")
    raw={k:x[:,:,j] for j,k in enumerate(names) if j<12 or j>=16}
    for a,b in (("F03","market20"),("F06","market20"),("K02","market_vol20"),("P02","breadth")):
        raw[a+"*"+b]=x[:,:,names.index(a)]*x[:,:,names.index(b)]
    out={}
    for k,v in raw.items():
        out["+"+k]=centered_rank(v,e).astype(np.float32)
        out["-"+k]=centered_rank(-v,e).astype(np.float32)
    if len(out)!=48:raise ValueError("Library drift")
    return out

def diagnostic(s,y,e):
    rows=[]
    for z,t,m in zip(s,y,e):
        ok=m&np.isfinite(z)&np.isfinite(t)
        if ok.sum()<100:continue
        a=z[ok];b=t[ok]
        if np.unique(a).size<2:continue
        ic=rank_ic(a,b);top=rankdata(a)/len(a)>.9
        if top.any() and np.isfinite(ic):rows.append((ic,float(b[top].mean())))
    if not rows:return dict(days=0,ic=np.nan,net=np.nan)
    return dict(days=len(rows),ic=float(np.mean(rows,axis=0)[0]),net=float(np.mean(rows,axis=0)[1]))

def redundancy(a,b,e):
    values=[]
    for x,y,m in zip(a,b,e):
        ok=m&np.isfinite(x)&np.isfinite(y)
        if ok.sum()<100:continue
        v=rank_ic(x[ok],y[ok])
        if np.isfinite(v):values.append(abs(v))
    return float(np.median(values)) if len(values)>=100 else np.nan

def select(library,y,e,base):
    # Only inner-year outcomes enter this function.
    current=diagnostic(base,y,e)
    selected=[];trials=[];total=np.zeros(y.shape,dtype=float)
    if current["days"]<100:return selected,trials
    blocked={}
    for step in range(4):
        candidates=[]
        for k in sorted(library):
            if k in selected:continue
            if selected:
                rho=redundancy(library[k],library[selected[-1]],e)
                if not np.isfinite(rho) or rho>=.85:blocked[k]=True
            if blocked.get(k):
                trials.append(dict(step=step+1,candidate=k,status="redundant_or_insufficient"));continue
            combined=(total+library[k])/(len(selected)+1)
            d=diagnostic(combined,y,e)
            passed=d["days"]>=100 and d["ic"]>0 and d["net"]>=current["net"]+.0002
            trials.append(dict(step=step+1,candidate=k,status="eligible" if passed else "gate_fail",**d))
            if passed:candidates.append((k,d))
        if not candidates:break
        k,d=min(candidates,key=lambda q:(-q[1]["net"],-q[1]["ic"],q[0]))
        selected.append(k);total+=library[k];current=d
    return selected,trials

def pool_score(lib,selected):
    if not selected:raise ValueError("Empty pool")
    return sum(lib[k].astype(float) for k in selected)/len(selected)

def holm(p):
    out={};prev=0.
    for i,k in enumerate(sorted(p,key=p.get)):
        prev=max(prev,min(1.,p[k]*(len(p)-i)));out[k]=prev
    return out
