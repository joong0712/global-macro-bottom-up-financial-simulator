"""V35 observable-path targets; no future information enters predictors."""
import numpy as np

def labels(op,hi,lo,cl,raw_open,raw_close,base,volume,eligible,years,slip,tax,commission=.00015):
    arrays=(op,hi,lo,cl,raw_open,raw_close,base,volume,eligible,slip)
    if any(a.shape!=op.shape for a in arrays) or len(years)!=len(op) or len(tax)!=len(op):
        raise ValueError("Unaligned path inputs")
    if np.any((years<2019)|(years>2024)):raise ValueError("Outside development dates")
    h=10;n=len(op)-h
    out=np.full((*op.shape,5),np.nan)
    close_out=np.full(op.shape,np.nan)
    counters=dict(eligible=0,observable=0,blocked_barrier=0,ambiguity=0,stop_gap=0,invalid_entry=0)
    if n<=0:return out,close_out,counters
    entry=op[1:n+1]
    same=((years[:n]-2019)//2)==((years[h:]-2019)//2)
    universe=eligible[:n]&same[:,None]
    counters["eligible"]=int(universe.sum())
    entry_ok=np.isfinite(entry)&(entry>0)&(raw_open[1:n+1]/base[1:n+1]-1<.295)
    counters["invalid_entry"]=int((universe&~entry_ok).sum())
    valid=universe&entry_ok&np.isfinite(slip[:n])
    active=valid.copy();blocked=np.zeros_like(valid);amb=np.zeros_like(valid);gap=np.zeros_like(valid)
    mfe=np.zeros_like(entry);mae=np.zeros_like(entry)
    target=np.zeros_like(entry);duration=np.full_like(entry,11.)
    exit_price=np.full_like(entry,np.nan);exit_tax=np.full_like(entry,np.nan)
    for j in range(1,h+1):
        sl=slice(j,n+j)
        o,a,b,c=op[sl],hi[sl],lo[sl],cl[sl]
        ro,rc,rb,v=raw_open[sl],raw_close[sl],base[sl],volume[sl]
        ok=(np.isfinite(o)&np.isfinite(a)&np.isfinite(b)&np.isfinite(c)&np.isfinite(ro)&np.isfinite(rc)&np.isfinite(rb)&np.isfinite(v)&
            (o>0)&(a>=np.maximum(o,c))&(b<=np.minimum(o,c))&(b>0)&(c>0)&(ro>0)&(rc>0)&(rb>0)&(v>0))
        valid&=ok
        with np.errstate(divide="ignore",invalid="ignore"):
            mfe=np.maximum(mfe,a/entry-1);mae=np.maximum(mae,1-b/entry)
            down_limit=(ro/rb-1<=-.295)|(rc/rb-1<=-.295)
        lower=entry*.97;upper=entry*1.05
        open_stop=active&ok&(o<=lower)
        open_target=active&ok&~open_stop&(o>=upper)
        rest=active&ok&~open_stop&~open_target
        stop_touch=rest&(b<=lower)
        target_touch=rest&~stop_touch&(a>=upper)
        amb|=stop_touch&(a>=upper)
        gap|=open_stop
        stop=open_stop|stop_touch;win=open_target|target_touch
        hit=stop|win
        blocked|=hit&down_limit
        event=hit&~down_limit
        px=np.where(open_stop,o,np.where(stop_touch,lower,upper))
        exit_price[event]=px[event]
        exit_tax[event]=tax[sl,None].repeat(op.shape[1],axis=1)[event]
        target[event&win]=1
        duration[event&win]=j
        active&=~hit
        if j==h:
            expiry=active&ok&~down_limit
            blocked|=active&ok&down_limit
            exit_price[expiry]=c[expiry]
            exit_tax[expiry]=tax[sl,None].repeat(op.shape[1],axis=1)[expiry]
    valid&=~blocked&np.isfinite(exit_price)&np.isfinite(exit_tax)
    with np.errstate(divide="ignore",invalid="ignore"):
        net=(exit_price/entry)*(1-slip[:n])*(1-commission-exit_tax)/((1+slip[:n])*(1+commission))-1
        gross=cl[h:]/entry-1
    valid&=np.isfinite(net)&np.isfinite(gross)
    for k,x in enumerate((target,mfe,mae,net,duration)):out[:n,:,k]=np.where(valid,x,np.nan)
    close_out[:n]=np.where(valid,gross,np.nan)
    counters.update(observable=int(valid.sum()),blocked_barrier=int((universe&blocked).sum()),
                    ambiguity=int((valid&amb).sum()),stop_gap=int((valid&gap).sum()))
    return out,close_out,counters
