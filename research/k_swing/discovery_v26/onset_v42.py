"""Operational pre-event cohorts and causal rank trajectory features."""
import numpy as np

def rank_changes(x,names):
    keys=("shock","range","G02","G03","F07","D04")
    out=[];labels=[]
    for k in keys:
        j=names.index(k)
        for lag in (3,10):
            a=np.full(x.shape[:2],np.nan,dtype=np.float32)
            a[lag:]=x[lag:,:,j]-x[:-lag,:,j]
            out.append(a);labels.append(f"{k}_delta{lag}")
    return np.stack(out,axis=-1),labels

def cohorts(g):
    valid=np.isfinite(g)
    return {"quiet":valid&(g>=np.log(.95))&(g<=np.log(1.05)),
            "rising":valid&(g>np.log(1.05)),
            "pullback":valid&(g<np.log(.95))}

def phase_audit(event,e,h):
    if h not in (5,20):raise ValueError("Unregistered phase")
    rows=[]
    for offset in range(h):
        z=event[offset::h];m=e[offset::h]&np.isfinite(z)
        n=int(m.sum());wins=int((m&(z==1)).sum())
        rows.append(dict(offset=offset,rows=n,events=wins,rate=wins/n if n else None))
    return rows
