"""V29 finite expression grammar; no eval(), fitting or future operators."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
import pandas as pd

LEAVES=("ret","gap","intraday","shock","range","vol20","resid","K02","P02","P03","P04","P06")
UNARY=("neg","delta5","mean5","negstd20")
BINARY=("mean","mul","min")
@dataclass(frozen=True)
class Tree:
    op:str
    args:tuple[str,...]
    def __post_init__(self):
        n=1 if self.op in ("leaf",*UNARY) else 2 if self.op in BINARY else 0
        if not n or len(self.args)!=n or any(a not in LEAVES for a in self.args):
            raise ValueError("Invalid expression")
        if n==2 and (self.args[0]>=self.args[1]):
            raise ValueError("Noncanonical binary expression")
    @property
    def name(self):return self.args[0] if self.op=="leaf" else f"{self.op}({','.join(self.args)})"
    @property
    def nodes(self):return 1 if self.op=="leaf" else 1+len(self.args)

def grammar():
    rng=np.random.default_rng(20261130)
    pairs=list(combinations(sorted(LEAVES),2))
    result=[Tree("leaf",(a,)) for a in LEAVES]
    result.extend(Tree(op,(a,)) for op in UNARY for a in LEAVES)
    for op in BINARY:
        result.extend(Tree(op,pairs[i]) for i in rng.permutation(len(pairs))[:20])
    if len(result)!=120 or len({t.name for t in result})!=120:raise ValueError("Grammar drift")
    return tuple(result)

def validate(leaves,eligible):
    d=eligible.index
    if not isinstance(d,pd.DatetimeIndex) or not len(d) or d.hasnans or not d.is_unique or not d.is_monotonic_increasing or d.min()<pd.Timestamp("2017-01-01") or d.max()>pd.Timestamp("2024-12-31"):
        raise ValueError("Outside registered development window")
    if not eligible.columns.is_unique or eligible.isna().to_numpy().any() or set(leaves)!=set(LEAVES):raise ValueError("Invalid panel schema")
    for f in leaves.values():
        if not f.index.equals(d) or not f.columns.equals(eligible.columns):raise ValueError("Unaligned leaves")

def normalize(leaves,eligible):
    validate(leaves,eligible)
    return {k:f.where(eligible).replace([np.inf,-np.inf],np.nan).rank(axis=1,pct=True)-.5 for k,f in leaves.items()}

def evaluate(tree,leaves,eligible):
    a=leaves[tree.args[0]];op=tree.op
    if op=="leaf":v=a
    elif op=="neg":v=-a
    elif op=="delta5":v=a-a.shift(5)
    elif op=="mean5":v=a.rolling(5,min_periods=5).mean()
    elif op=="negstd20":v=-a.rolling(20,min_periods=20).std(ddof=0)
    else:
        b=leaves[tree.args[1]]
        if op=="mean":v=(a+b)/2
        elif op=="mul":v=a*b
        elif op=="min":v=np.minimum(a,b)
        else:raise ValueError("Invalid operator")
    return v.where(eligible).replace([np.inf,-np.inf],np.nan)

def train_objectives(history,trees,blocks):
    scores={}
    for name,results in history.items():
        v=[results[b] for b in blocks]
        if all(x["days"]>=100 and x["coverage"]>=.60 and x["ic"]>0 and x["net_top"]>0 and np.isfinite(x["downside"]) for x in v):
            scores[name]=(min(x["net_top"] for x in v),min(x["ic"] for x in v),-max(x["downside"] for x in v),-trees[name].nodes)
    return scores

def pareto(scores):
    return sorted(k for k,v in scores.items() if not any(all(a>=b for a,b in zip(w,v)) and any(a>b for a,b in zip(w,v)) for j,w in scores.items() if j!=k))

def choose(history,trees,blocks):
    scores=train_objectives(history,trees,blocks)
    frontier=pareto(scores)
    selected=min(frontier,key=lambda k:(*[-v for v in scores[k]],k)) if frontier else None
    return selected,frontier
