"""Fixed surge/trend events and same-date volatility/liquidity matched contrasts."""
import numpy as np
from scipy.stats import rankdata
from .candidate_study import rank_ic

def event_labels(op,cl,raw_open,base,eligible,years,kind):
    if kind not in ("surge","trend"):raise ValueError("Unknown event")
    if np.any((years<2019)|(years>2024)):raise ValueError("Outside development dates")
    if any(a.shape!=op.shape for a in (cl,raw_open,base,eligible)) or len(years)!=len(op):raise ValueError("Shape mismatch")
    h=5 if kind=="surge" else 20
    n=len(op)-h
    target=np.full(op.shape,np.nan);gross=target.copy()
    if n<=0:return target,gross
    entry=op[1:n+1]
    same=((years[:n]-2019)//2)==((years[h:]-2019)//2)
    with np.errstate(divide="ignore",invalid="ignore"):
        ok=eligible[:n]&same[:,None]&np.isfinite(entry)&(entry>0)&(raw_open[1:n+1]/base[1:n+1]-1<.295)
        prev=entry;tot=np.zeros_like(entry);ab=tot.copy();pos=tot.copy()
        for j in range(1,h+1):
            c=cl[j:n+j]
            good=np.isfinite(c)&(c>0)&np.isfinite(op[j:n+j])&(op[j:n+j]>0)
            ok&=good
            step=np.log(c/prev);tot+=step;ab+=np.abs(step);pos+=step>0;prev=c
        g=cl[h:]/entry-1
        event=g>=.10 if kind=="surge" else (g>=.05)&(tot/ab>=.4)&(pos>=12)
    ok&=np.isfinite(g)
    target[:n]=np.where(ok,event.astype(float),np.nan)
    gross[:n]=np.where(ok,g,np.nan)
    return target,gross

def matched(x,raw,event,vol,turn,e):
    """One date: equal-date aggregation is performed by caller."""
    ok=e&np.isfinite(event)&np.isfinite(x).all(-1)&np.isfinite(raw).all(-1)&np.isfinite(vol)&np.isfinite(turn)
    z=x[ok];a=raw[ok];y=event[ok];v=vol[ok];q=turn[ok]
    if len(y)<100:return None
    win=y==1;lose=y==0
    if win.sum()<5 or lose.sum()<5:return None
    cell=np.minimum((v*3).astype(int),2)*3+np.minimum((q*3).astype(int),2)
    dif=[];rw=[];rl=[];weights=[]
    for c in range(9):
        w=win&(cell==c);l=lose&(cell==c)
        if w.sum()<5 or l.sum()<5:continue
        dif.append(z[w].mean(0)-z[l].mean(0))
        rw.append(a[w].mean(0));rl.append(a[l].mean(0));weights.append(w.sum())
    if not weights:return None
    return dict(diff=np.average(dif,axis=0,weights=weights),raw_win=np.average(rw,axis=0,weights=weights),
                raw_control=np.average(rl,axis=0,weights=weights),unmatched=z[win].mean(0)-z[lose].mean(0),
                matched_events=int(sum(weights)),events=int(win.sum()))

def event_metrics(score,event,gross,net,e,prob=False,constant=None):
    rows=[];n=0
    for s,t,g,c,m in zip(score,event,gross,net,e):
        ok=m&np.isfinite(s)&np.isfinite(t)&np.isfinite(g)&np.isfinite(c)
        if ok.sum()<100:continue
        a=s[ok];b=t[ok];n+=int(ok.sum())
        if np.unique(a).size<2 or np.unique(b).size<2:continue
        top=rankdata(a)/len(a)>.9
        if not top.any():continue
        rows.append([rank_ic(a,b),b.mean(),b[top].mean(),g[ok][top].mean(),c[ok][top].mean(),
                     ((a-b)**2).mean() if prob else np.nan,((constant-b)**2).mean() if prob else np.nan])
    keys=("event_ic","base_rate","top_event_rate","top_gross","top_net","brier","constant_brier")
    if not rows:return dict(days=0,paired_rows=n)
    a=np.asarray(rows)
    result={k:float(np.mean(a[:,i])) if np.isfinite(a[:,i]).all() else None for i,k in enumerate(keys)}
    result.update(days=len(rows),paired_rows=n,lift=result["top_event_rate"]/result["base_rate"] if result["base_rate"]>0 else None)
    return result

def p_two(a):
    a=np.asarray(a,dtype=float)
    # retain chronological spacing; missing dates remain missing inside sampled blocks.
    if np.isfinite(a).sum()<100:return 1.
    rng=np.random.default_rng(20261130);n=len(a)
    mean=np.nanmean(a)
    starts=rng.integers(0,n,size=(5000,int(np.ceil(n/20))))
    idx=((starts[:,:,None]+np.arange(20))%n).reshape(5000,-1)[:,:n]
    b=a[idx];counts=np.isfinite(b).sum(1)
    null=np.divide(np.nansum(b,axis=1),counts,out=np.full(5000,np.nan),where=counts>0)-mean
    return float((1+np.sum(np.abs(null[np.isfinite(null)])>=abs(mean)))/(1+np.isfinite(null).sum()))
