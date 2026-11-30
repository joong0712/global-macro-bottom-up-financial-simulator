"""Directional ranking corrections, not execution policies or calibrated probabilities."""
import numpy as np
from scipy.special import logit,softmax
from .probability_v46 import selected_indices
from .direction_path_v41 import fit_binary,predict_binary
from .evolution_v48 import magnitude_mask,fit_conditional
from .formula_v45 import predict_formula

def exclusive_target(y,d):
    return np.where((y==1)&(d==0),1.,np.where((y==0)&(d==1),0.,np.nan))

def rank_score(base,direction,e,amplitude=.25):
    out=np.full(base.shape,np.nan)
    out[e]=logit(np.clip(base[e],1e-9,1-1e-9))+amplitude*np.clip(direction[e],-1,1)
    if not np.isfinite(out[e]).all():raise ValueError("Direction score coverage")
    return out

def fit_direction(x,y,d,p,e,names,kind):
    target=exclusive_target(y,d)
    top=magnitude_mask(p,e)
    if kind=="linear":
        try:m=fit_binary(x,target,top,20)
        except ValueError as exc:return None,dict(reason=str(exc))
        return dict(kind=kind,model=m),dict(coef=m["model"].coef_.tolist(),intercept=m["model"].intercept_.tolist(),mu=m["mu"].tolist(),sd=m["sd"].tolist(),days=m["days"],rows=m["rows"])
    m,info=fit_conditional(x,target,top,names)
    if m is None:return None,info
    if info["nodes"]>15:return None,{**info,"reason":"COMPLEXITY"}
    raw=predict_formula(m,x,e)
    if not np.isfinite(raw[e]).all():return None,{**info,"reason":"NONFINITE"}
    mu=float(raw[e].mean());sd=float(raw[e].std())
    if sd<=1e-12:return None,{**info,"reason":"CONSTANT"}
    return dict(kind=kind,model=m,mu=mu,sd=sd),{**info,"mu":mu,"sd":sd}

def direction_predict(m,x,e):
    if m["kind"]=="linear":return 2*predict_binary(m["model"],x,e)-1
    return np.clip((predict_formula(m["model"],x,e)-m["mu"])/m["sd"],-1,1)

def daily_events(s,y,d,e,min_names,fraction):
    a=np.full((len(s),7),np.nan);counts=np.zeros(6,np.int64)
    for i,(p,u,v,m) in enumerate(zip(s,y,d,e)):
        if m.sum()<min_names:continue
        ix=selected_indices(p,m,fraction);counts[0]+=len(ix)
        ix=ix[np.isfinite(u[ix])&np.isfinite(v[ix])]
        counts[1]+=len(ix)
        if not len(ix):continue
        up=u[ix]==1;dn=v[ix]==1
        z=np.array([(up&~dn).sum(),(~up&dn).sum(),(up&dn).sum(),(~up&~dn).sum()])
        counts[2:]+=z
        a[i,:6]=[up.mean(),dn.mean(),z[0]/len(ix),z[1]/len(ix),z[2]/len(ix),z[3]/len(ix)]
        if z[0]+z[1]:a[i,6]=z[0]/(z[0]+z[1])
    return a,dict(zip(("selected","observed","up_only","down_only","both","neither"),map(int,counts)))

def rule_direction(rule,x):
    i,j,amp=rule
    return np.clip((1 if i%2==0 else -1)*x[...,i//2]+(1 if j%2==0 else -1)*x[...,j//2],-1,1)

def policy_search(x,p,y,d,e,names,min_names,learn=True,episodes=96):
    rng=np.random.default_rng(20261130)
    dates=np.flatnonzero((e.sum(1)>=min_names)&((e&np.isfinite(y)&np.isfinite(d)).sum(1)>=min_names))
    if len(dates)<40:return None,dict(reason="INSUFFICIENT_POLICY_DATES",days=len(dates))
    dates=dates[np.linspace(0,len(dates)-1,min(64,len(dates)),dtype=int)]
    x,p,y,d,e=[a[dates] for a in (x,p,y,d,e)]
    baseline,_=daily_events(p,y,d,e,min_names,.05)
    n=2*len(names);first=np.zeros(n);second=np.zeros((n,n));amp=np.zeros(3)
    strengths=(.125,.25,.5);cache={};trials=[];best=None;moving=0.
    for ep in range(episodes):
        a=softmax(first);i=int(rng.choice(n,p=a))
        z=second[i].copy();z[2*(i//2):2*(i//2)+2]=-np.inf
        b=softmax(z);j=int(rng.choice(n,p=b))
        c=softmax(amp);k=int(rng.choice(3,p=c))
        rule=(min(i,j),max(i,j),strengths[k])
        if rule not in cache:
            score=rank_score(p,rule_direction(rule,x),e,rule[2])
            events,_=daily_events(score,y,d,e,min_names,.05)
            ok=np.isfinite(events[:,0])&np.isfinite(baseline[:,0])
            if ok.sum()<40:reward=-1.
            else:
                up_loss=float(np.mean(baseline[ok,0]-events[ok,0]))
                reward=float(np.mean(events[ok,2]-events[ok,3])-2*max(0.,up_loss-.005))
            cache[rule]=(reward,int(ok.sum()))
        reward,n_days=cache[rule];adv=reward-moving;moving=.9*moving+.1*reward
        if learn:
            da=-a;da[i]+=1;db=-b;db[j]+=1;dc=-c;dc[k]+=1
            first+=adv*da;second[i]+=adv*db;amp+=adv*dc
        trials.append(dict(episode=ep+1,rule=list(rule),reward=reward,days=n_days))
        if n_days>=40 and (best is None or (-reward,rule)<(-best[0],best[1])):best=(reward,rule)
    if best is None:return None,dict(reason="NO_POLICY_RULE",trials=trials)
    rule=best[1]
    def term(i):return ("+" if i%2==0 else "-")+names[i//2]
    return rule,dict(formula=term(rule[0])+term(rule[1]),amplitude=rule[2],reward=best[0],episodes=episodes,unique=len(cache),sample_dates=len(dates),trials=trials,first_policy=softmax(first).tolist(),second_logits=second.tolist(),amplitude_policy=softmax(amp).tolist(),entropy=float(-np.sum(softmax(first)*np.log(softmax(first)))))
