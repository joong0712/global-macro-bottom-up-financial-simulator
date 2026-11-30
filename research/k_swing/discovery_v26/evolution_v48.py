"""Probability-only symbolic search, with signal-time magnitude preselection."""
import numpy as np
from scipy.stats import rankdata
from .formula_v45 import signed_corr
from .probability_v46 import selected_indices,gate_probability
from .winner_v39 import p_two

def magnitude_mask(score,e):
    out=np.zeros(e.shape,bool)
    for i,(s,m) in enumerate(zip(score,e)):
        out[i,selected_indices(s,m,.20)]=True
    return out

def fit_conditional(x,y,e,names):
    from gplearn.genetic import SymbolicRegressor
    from gplearn.fitness import make_fitness
    rng=np.random.default_rng(20261130);xx=[];yy=[]
    for a,b,m in zip(x,y,e):
        ix=np.flatnonzero(m&np.isfinite(b)&np.isfinite(a).all(-1))
        if len(ix)<20 or np.unique(b[ix]).size<2:continue
        z=rankdata(b[ix])/len(ix)-.5
        j=rng.choice(len(ix),16,replace=False)
        xx.append(a[ix[j]]);yy.append(z[j])
    if len(xx)<100:return None,dict(reason="INSUFFICIENT_TRAINING",sample_days=len(xx))
    metric=make_fitness(function=signed_corr,greater_is_better=True,wrap=False)
    model=SymbolicRegressor(population_size=128,generations=12,tournament_size=12,
        init_depth=(1,3),function_set=("add","sub","mul","div","abs","neg"),
        const_range=(-.5,.5),metric=metric,parsimony_coefficient=.002,
        random_state=20261130,n_jobs=1,feature_names=list(names),stopping_criteria=1.)
    model.fit(np.concatenate(xx),np.concatenate(yy))
    return model,dict(formula=str(model._program),nodes=int(model._program.length_),
        sample_days=len(xx),sample_rows=16*len(xx),
        generations=[dict(generation=int(i),fitness=float(f),length=float(l))
        for i,f,l in zip(model.run_details_["generation"],model.run_details_["best_fitness"],model.run_details_["best_length"])])

def conditional_score(magnitude,direction,e):
    """Scores on selected magnitude subset strictly outrank others."""
    out=np.full(e.shape,np.nan)
    chosen=magnitude_mask(magnitude,e)
    for i,(m,d,ok,top) in enumerate(zip(magnitude,direction,e,chosen)):
        if top.sum()<2 or not np.isfinite(d[top]).all() or np.ptp(d[top])<=1e-12:continue
        rest=ok&~top
        if rest.any():out[i,rest]=rankdata(m[rest])/rest.sum()
        out[i,top]=1+rankdata(d[top])/top.sum()
    return out

def paired_days(score,y,down,e,min_names):
    out=np.full((len(y),2),np.nan);counts=np.zeros(4,dtype=int)
    for i,(s,u,d,m) in enumerate(zip(score,y,down,e)):
        if m.sum()<min_names:continue
        ix=selected_indices(s,m,.05);ok=ix[np.isfinite(u[ix])&np.isfinite(d[ix])]
        if not len(ok):continue
        a=u[ok]==1;b=d[ok]==1
        up=int((a&~b).sum());dn=int((~a&b).sum());both=int((a&b).sum())
        counts+=[up,dn,both,int((~a&~b).sum())]
        out[i,0]=a.mean()
        if up+dn:out[i,1]=up/(up+dn)
    return out,dict(zip(("up_only","down_only","both","neither"),map(int,counts)))

def compare(a,b):
    diff=a-b;out={}
    for j,k in enumerate(("up","exclusive")):
        z=diff[:,j];ok=np.isfinite(z)
        out[k]=dict(days=int(ok.sum()),delta=float(z[ok].mean()) if ok.any() else None,p=p_two(z))
    return out

def gate(summary,nodes,finite,paired,conditional=False):
    why=gate_probability(summary,nodes,finite)
    if why:return why
    if summary["top"]["0.05"]["p"]>.05/12:return "WEAK_BLOCK_EVIDENCE"
    up=paired["up"];ex=paired["exclusive"]
    if up["days"]<100 or up["delta"] is None:return "INSUFFICIENT_PAIRED_DAYS"
    if conditional:
        if up["delta"]<-.02:return "UPWARD_PRECISION_LOSS"
        if ex["days"]<100 or ex["delta"] is None:return "INSUFFICIENT_DIRECTION_DAYS"
        if ex["delta"]<.03:return "WEAK_DIRECTION_GAIN"
        if ex["p"]>.05/12:return "WEAK_DIRECTION_EVIDENCE"
    else:
        if up["delta"]<.005:return "NO_INCREMENTAL_UPLIFT"
        if up["p"]>.05/12:return "WEAK_INCREMENTAL_EVIDENCE"
    return None
