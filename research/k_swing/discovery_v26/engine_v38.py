"""V38 fixed-budget engines; no evaluation labels in search."""
import numpy as np
from .pool_v37 import diagnostic,library
from .candidate_study import rank_ic

def symbolic_fit(x,y,e,names):
    from gplearn.genetic import SymbolicRegressor
    rng=np.random.default_rng(20261130)
    aa=[];bb=[]
    for a,b,m in zip(x,y,e):
        idx=np.flatnonzero(m&np.isfinite(a).all(1)&np.isfinite(b))
        if len(idx)<100:continue
        j=rng.choice(idx,32,replace=False)
        aa.append(a[j]);bb.append(b[j])
    if len(aa)<100:raise ValueError("Insufficient symbolic training dates")
    model=SymbolicRegressor(population_size=100,generations=8,tournament_size=10,
        init_depth=(1,3),function_set=("add","sub","mul","div","abs","neg"),
        const_range=(-.5,.5),metric="mean absolute error",parsimony_coefficient=.0002,
        random_state=20261130,n_jobs=1,feature_names=list(names),stopping_criteria=0.)
    model.fit(np.concatenate(aa),np.concatenate(bb))
    audit={"formula":str(model._program),"nodes":int(model._program.length_),"sample_days":len(aa),
           "sample_rows":32*len(aa),"generations":[{"generation":int(i),"fitness":float(f),"length":float(l)} for i,f,l in zip(model.run_details_["generation"],model.run_details_["best_fitness"],model.run_details_["best_length"])]}
    return model,audit

def symbolic_predict(model,x,e):
    out=np.full(e.shape,np.nan)
    for i,(z,m) in enumerate(zip(x,e)):
        ok=m&np.isfinite(z).all(1)
        if ok.any():out[i,ok]=model.predict(z[ok])
    return out

def softmax(logits,blocked=None):
    z=logits.copy()
    if blocked is not None:z[blocked]=-np.inf
    p=np.exp(z-np.max(z))
    return p/p.sum()

def policy_fit(x,y,e,names):
    valid=np.flatnonzero((e&np.isfinite(y)).sum(1)>=100)
    if len(valid)<40:raise ValueError("Insufficient policy training dates")
    idx=valid[np.linspace(0,len(valid)-1,min(64,len(valid)),dtype=int)]
    lib=library(x[idx],e[idx],names);keys=sorted(lib);n=len(keys)
    rng=np.random.default_rng(20261130)
    first=np.zeros(n);second=np.zeros((n,n));baseline=0.
    trials=[];cache={};best=None
    for ep in range(64):
        p=softmax(first);i=int(rng.choice(n,p=p))
        q=softmax(second[i],i);j=int(rng.choice(n,p=q))
        k=tuple(sorted((keys[i],keys[j])))
        if k not in cache:
            a,b=lib[k[0]],lib[k[1]]
            d=diagnostic((a+b)/2,y[idx],e[idx])
            rs=[]
            for aa,bb,mm in zip(a,b,e[idx]):
                ok=mm&np.isfinite(aa)&np.isfinite(bb)
                if ok.sum()<100:continue
                rho=rank_ic(aa[ok],bb[ok])
                if np.isfinite(rho):rs.append(abs(rho))
            rho=float(np.median(rs)) if len(rs)>=40 else np.nan
            reward=d["net"]-.002*max(0.,rho-.5) if d["days"]>=40 and np.isfinite(d["net"]) and np.isfinite(rho) else -.05
            cache[k]=(d,rho,float(reward))
        d,rho,reward=cache[k]
        adv=reward-baseline;baseline=.9*baseline+.1*reward
        grad=-p;grad[i]+=1
        grad2=-q;grad2[j]+=1
        first+=20*adv*grad;second[i]+=20*adv*grad2
        trials.append(dict(episode=ep+1,formula=list(k),reward=reward,rho=rho,**d))
        if d["days"]>=40 and d["ic"]>0 and np.isfinite(rho) and rho<.85:
            if best is None or (-reward,k)<(-best[0],best[1]):best=(reward,k)
    return (list(best[1]) if best else []),dict(trials=trials,training_dates=len(idx),unique_formulas=len(cache))

def policy_predict(selected,x,e,names):
    if len(selected)!=2:raise ValueError("Expected two terms")
    lib=library(x,e,names)
    return (lib[selected[0]].astype(float)+lib[selected[1]].astype(float))/2

def diagnose_failure(diag,net,gross):
    """Deterministic indicators of possible failure, not causal findings."""
    findings=[]
    def add(code,metrics,suggestion):findings.append(dict(code=code,evidence=metrics,suggestion=suggestion))
    days=diag.get("days",0);ic=diag.get("barrier_ic");top=diag.get("top_net")
    n=net.get("strategy_cagr_pct");g=gross.get("strategy_cagr_pct")
    def finite(x):return x is not None and np.isfinite(x)
    if days<100:add("INSUFFICIENT_SAMPLE",{"days":days},"audit feature coverage and label censoring")
    if finite(ic) and ic<=0:add("NONPOSITIVE_IC",{"barrier_ic":ic},"test new directional information, not sign-flip on evaluation")
    if finite(ic) and finite(top) and ic>0 and top<=0:add("RANK_ABSOLUTE_GAP",{"ic":ic,"top_net":top},"train absolute net or path outcomes")
    if finite(n) and finite(g) and n<=0<g:add("COST_SENSITIVE",{"net_cagr":n,"gross_cagr":g},"evaluate cost and turnover attribution separately")
    if finite(g) and g<=0:add("INSUFFICIENT_GROSS_EDGE",{"gross_cagr":g},"seek new features and conditional directional signal")
    c=net.get("counters",{});trades=net.get("trades",0)
    stops=c.get("stop_exits")
    if finite(stops) and trades>0 and stops/trades>.5:add("FREQUENT_STOPS",{"stop_exits":stops,"trades":trades},"audit path timing and gap risk")
    beyond=c.get("stop_beyond_threshold")
    if finite(beyond) and beyond>0:add("STOP_OVERRUN",{"beyond":beyond},"audit gap and blocked exits")
    rho=diag.get("redundancy")
    if finite(rho) and rho>=.85:add("HIGH_REDUNDANCY",{"rho":rho},"evaluate incremental information")
    missing=[k for k,v in (("barrier_ic",ic),("top_net",top),("net_cagr",n),("gross_cagr",g),("stop_exits",stops),("stop_beyond_threshold",beyond),("redundancy",rho)) if not finite(v)]
    return dict(findings=findings,unmeasured=missing)
