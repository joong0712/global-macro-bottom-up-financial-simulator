"""Finite recursive trees, structural canonicalization, and train-only search."""
from dataclasses import dataclass
import numpy as np
from .expression_v29 import LEAVES,UNARY,BINARY,choose

@dataclass(frozen=True)
class Node:
    op:str
    children:tuple=()
    def __post_init__(self):
        if self.op in LEAVES:
            if self.children:raise ValueError("Leaf with children")
        elif self.op in UNARY:
            if len(self.children)!=1:raise ValueError("Unary arity")
        elif self.op in BINARY:
            if len(self.children)!=2 or self.children[0].name>=self.children[1].name:raise ValueError("Noncanonical binary")
        else:raise ValueError("Unknown operation")
        if any(not isinstance(c,Node) for c in self.children):raise ValueError("Invalid child")
        if self.op=="neg" and self.children[0].op=="neg":raise ValueError("Double negation")
    @property
    def name(self):return self.op if not self.children else f"{self.op}({','.join(c.name for c in self.children)})"
    @property
    def nodes(self):return 1+sum(c.nodes for c in self.children)
    @property
    def depth(self):return 0 if not self.children else 1+max(c.depth for c in self.children)

def build(op,children=()):
    if op in BINARY:children=tuple(sorted(children,key=lambda n:n.name))
    return Node(op,tuple(children))

def valid(t):return 2<=t.depth<=3 and t.nodes<=7

def generate(rng,depth):
    if depth<=0 or rng.random()<.25:return Node(str(rng.choice(LEAVES)))
    op=str(rng.choice((*UNARY,*BINARY)))
    return build(op,tuple(generate(rng,depth-1) for _ in range(1 if op in UNARY else 2)))

def paths(t,p=()):
    yield p,t
    for i,c in enumerate(t.children):yield from paths(c,p+(i,))

def replace(t,path,sub):
    if not path:return sub
    i=path[0];children=list(t.children)
    children[i]=replace(children[i],path[1:],sub)
    return build(t.op,children)

def offspring(rng,a,b):
    p=list(paths(a));path=p[int(rng.integers(len(p)))][0]
    if rng.random()<.5:sub=generate(rng,2)
    else:
        q=list(paths(b));sub=q[int(rng.integers(len(q)))][1]
    return replace(a,path,sub)

def evaluate(t,ranks,eligible):
    def rec(n):
        if not n.children:return ranks[n.op]
        a=rec(n.children[0])
        if n.op=="neg":return -a
        if n.op=="delta5":return a-a.shift(5)
        if n.op=="mean5":return a.rolling(5,min_periods=5).mean()
        if n.op=="negstd20":return -a.rolling(20,min_periods=20).std(ddof=0)
        b=rec(n.children[1])
        if n.op=="mean":return (a+b)/2
        if n.op=="mul":return a*b
        if n.op=="min":return np.minimum(a,b)
        raise ValueError("Unknown operation")
    if not valid(t):raise ValueError("Tree exceeds registered grammar")
    return rec(t).where(eligible).replace([np.inf,-np.inf],np.nan)

def fitness(name,history,trees,blocks):
    rows=[history[name][b] for b in blocks]
    ok=all(r["days"]>=100 and r["coverage"]>=.60 and all(np.isfinite(r[k]) for k in ("net_top","ic","downside")) for r in rows)
    if not ok:return (1,0.,0.,0.,trees[name].nodes,name)
    return (0,-min(r["net_top"] for r in rows),-min(r["ic"] for r in rows),max(r["downside"] for r in rows),trees[name].nodes,name)

def search(method,seed,blocks,score):
    if method not in ("random","gp"):raise ValueError("Unknown method")
    rng=np.random.default_rng(seed)
    trees={};history={};generation={}
    sizes=[64] if method=="random" else [16]*4
    for gen,size in enumerate(sizes):
        pool=sorted(trees,key=lambda n:fitness(n,history,trees,blocks))[:8]
        added=0
        for attempt in range(10000):
            if added==size:break
            try:
                if gen==0:t=generate(rng,3)
                else:
                    a,b=rng.choice(pool,size=2,replace=True)
                    t=offspring(rng,trees[a],trees[b])
            except ValueError:continue
            if not valid(t) or t.name in trees:continue
            result=score(t)
            if set(result)!=set(blocks):raise ValueError("Search received non-training metrics")
            trees[t.name]=t;history[t.name]=result;generation[t.name]=gen
            added+=1
        if added!=size:raise ValueError("Unable to fill registered budget")
    if len(trees)!=64:raise ValueError("Budget drift")
    name,frontier=choose(history,trees,blocks)
    return trees,history,generation,name,frontier
