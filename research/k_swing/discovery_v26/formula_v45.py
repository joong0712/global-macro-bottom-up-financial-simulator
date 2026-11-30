"""Fixed-budget symbolic discovery with signed rather than absolute fitness."""
import numpy as np
from scipy.stats import rankdata

LEAVES45=("shock","range","vol20","P02","F07","G01","G02","G03","G04","G06",
          "D01","D02","D03","D04","L01","L04","L05","L07","L10","L12")

def signed_corr(y,p,w):
    if not np.isfinite(p).all() or not np.isfinite(y).all():return -1.
    total=w.sum()
    if total<=0:return 0.
    a=y-np.dot(y,w)/total;b=p-np.dot(p,w)/total
    den=np.sqrt(np.dot(a*a,w)*np.dot(b*b,w))
    return float(np.clip(np.dot(a*b,w)/den,-1,1)) if np.isfinite(den) and den>1e-12 else 0.

def fit_formula(x,y,e,names=LEAVES45):
    from gplearn.genetic import SymbolicRegressor
    from gplearn.fitness import make_fitness
    rng=np.random.default_rng(20261130)
    xx=[];yy=[]
    for a,b,m in zip(x,y,e):
        ix=np.flatnonzero(m&np.isfinite(a).all(1)&np.isfinite(b))
        if len(ix)<100:continue
        z=rankdata(b[ix])/len(ix)-.5
        if np.unique(z).size<2:continue
        j=rng.choice(len(ix),48,replace=False)
        xx.append(a[ix[j]]);yy.append(z[j])
    if len(xx)<100:raise ValueError("Insufficient symbolic target days")
    metric=make_fitness(function=signed_corr,greater_is_better=True,wrap=False)
    model=SymbolicRegressor(population_size=128,generations=12,tournament_size=12,
        init_depth=(1,3),function_set=("add","sub","mul","div","abs","neg"),
        const_range=(-.5,.5),metric=metric,parsimony_coefficient=.002,
        random_state=20261130,n_jobs=1,feature_names=list(names),stopping_criteria=1.)
    model.fit(np.concatenate(xx),np.concatenate(yy))
    audit=dict(formula=str(model._program),nodes=int(model._program.length_),sample_days=len(xx),
       sample_rows=48*len(xx),generations=[dict(generation=int(i),fitness=float(f),length=float(l))
       for i,f,l in zip(model.run_details_["generation"],model.run_details_["best_fitness"],model.run_details_["best_length"])])
    return model,audit

def predict_formula(model,x,e):
    out=np.full(e.shape,np.nan)
    for i in range(0,len(x),20):
        a=x[i:i+20];ok=e[i:i+20]&np.isfinite(a).all(-1)
        if ok.any():out[i:i+20][ok]=model.predict(a[ok])
    return out

def score_diagnostic(s,net,gross,event,e,min_names):
    rows=[];eligible=int((e&np.isfinite(net)&np.isfinite(gross)&np.isfinite(event)).sum());paired=0
    for a,b,c,d,m in zip(s,net,gross,event,e):
        ok=m&np.isfinite(a)&np.isfinite(b)&np.isfinite(c)&np.isfinite(d)
        if ok.sum()<min_names:continue
        a,b,c,d=a[ok],b[ok],c[ok],d[ok];paired+=len(a)
        if np.unique(a).size<2 or np.unique(b).size<2:continue
        ar=rankdata(a);br=rankdata(b);ic=np.corrcoef(ar,br)[0,1]
        top=ar/len(a)>.9
        if top.any() and np.isfinite(ic):rows.append([ic,b[top].mean(),c[top].mean(),(d[top]==1).mean(),(d[top]==-1).mean(),(d==1).mean()])
    if not rows:return dict(days=0,paired_rows=paired,eligible_rows=eligible)
    z=np.mean(rows,axis=0)
    return dict(days=len(rows),paired_rows=paired,eligible_rows=eligible,ic=float(z[0]),top_net=float(z[1]),top_gross=float(z[2]),top_up=float(z[3]),top_down=float(z[4]),base_up=float(z[5]))

def gate(candidate,baseline,nodes,finite):
    if nodes>15:return "COMPLEXITY"
    if not finite:return "NONFINITE"
    if min(candidate.get("days",0),baseline.get("days",0))<100:return "INSUFFICIENT_OR_CONSTANT"
    if candidate["ic"]<=0:return "NONPOSITIVE_IC"
    if candidate["top_net"]<=0:return "NONPOSITIVE_NET"
    if candidate["top_net"]<baseline["top_net"]+.0002:return "NO_INCREMENTAL_NET"
    return None
