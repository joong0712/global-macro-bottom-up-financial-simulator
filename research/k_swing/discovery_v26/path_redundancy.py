"""V28 exact pairwise Spearman, aggregate only, development dates."""
import argparse,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .expanded_study import load_market,PERIODS
from .path_v28 import compute
from .liquidity_v27 import compute as liquidity
from ..indicators_v26 import compute as legacy
from ..factors import compute_symbol_factors
from ..indicators_expanded import compute_indicators
from ..pipeline import panel,config

def pair_corr(x,z):
    out=np.full((x.shape[1],z.shape[1]),np.nan)
    ok=np.isfinite(z)
    groups={}
    for j in range(z.shape[1]):groups.setdefault(ok[:,j].tobytes(),[]).append(j)
    for i in range(x.shape[1]):
        for js in groups.values():
            mask=np.isfinite(x[:,i])&ok[:,js[0]]
            if mask.sum()<100:continue
            a=rankdata(x[mask,i]);a-=a.mean()
            b=rankdata(z[np.ix_(mask,js)],axis=0);b-=b.mean(axis=0)
            den=np.linalg.norm(a)*np.linalg.norm(b,axis=0)
            out[i,js]=np.clip(np.divide(a@b,den,out=np.full(len(js),np.nan),where=den>0),-1,1)
    return out

def run(root,out,private):
    p=load_market(root)
    e=panel.universe(p,config.PRIMARY)
    dates=p.sessions[p.sessions.year>=2019]
    codes=e.columns[e.loc[dates].any()]
    scale=p.factor.cumprod()
    op=p.open.where(p.traded).div(scale);cl=p.close.where(p.traded).div(scale);q=p.amount.where(p.traded)
    m=np.log(cl.where(cl>0)).diff().where(e).mean(axis=1)
    old=legacy(cl,q,m,20,research_end="2024-12-31")
    f,comp=compute(op,cl,q,e,old["K02"])
    liq=liquidity(op,cl,q,e)
    comp.update({k:old[k].where(e) for k in ("K01","K02")})
    comp.update({k:liq[k] for k in ("L01","L02")})
    del old,liq,op,cl,q
    cn=list(f);bn=list(comp)
    x=np.stack([v.loc[dates,codes].to_numpy(dtype=float) for v in f.values()],axis=2)
    z=np.stack([v.loc[dates,codes].to_numpy(dtype=float) for v in comp.values()],axis=2)
    del f,comp
    private.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    cube=None;names=None
    for j,code in enumerate(codes):
        bars=pd.DataFrame({k:getattr(p,k)[code]/scale[code] for k in ("open","high","low","close")})
        bars["volume"]=p.volume[code];bars["turnover"]=p.amount[code]
        bars=bars.where(p.traded[code],axis=0)
        f=pd.concat([compute_symbol_factors(bars).add_prefix("legacy__"),compute_indicators(bars).add_prefix("ta__")],axis=1)
        f["ta__awesome_5_34"]/=bars.close
        f["ta__force_index_13_normalized"]*=scale[code]
        f=f.loc[dates].where(e.loc[dates,code],axis=0).replace([np.inf,-np.inf],np.nan)
        if cube is None:
            names=list(f.columns)
            if len(names)!=188 or len(set(names))!=188:raise ValueError("Legacy feature schema drift")
            cube=np.lib.format.open_memmap(private/"legacy.npy",mode="w+",dtype="float64",shape=(len(dates),len(codes),188))
        if list(f.columns)!=names:raise ValueError("Legacy feature schema drift")
        cube[:,j,:]=f.to_numpy()
        if j%100==0:print(f"legacy features {j+1}/{len(codes)}",flush=True)
    cube.flush()
    del p,e,scale
    daily=np.full((len(dates),len(cn),len(names)+len(bn)),np.nan)
    def day(i):return pair_corr(x[i],np.column_stack([cube[i],z[i]]))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(dates),16):
            end=min(start+16,len(dates))
            for i,a in zip(range(start,end),pool.map(day,range(start,end))):daily[i]=a
            if start%128==0:print(f"pair correlations {start}/{len(dates)}",flush=True)
    rows=[]
    for period,(a,b) in PERIODS.items():
        d=daily[(dates>=a)&(dates<=b)]
        med=np.ma.median(np.ma.masked_invalid(d),axis=0).filled(np.nan)
        count=np.isfinite(d).sum(0)
        for i,k in enumerate(cn):
            for j,n in enumerate(names+bn):rows.append(dict(period=period,candidate=k,reference=n,rho=float(med[i,j]),days=int(count[i,j])))
    df=pd.DataFrame(rows)
    df.to_csv(out/"path_redundancy.csv",index=False)
    top=df[df.days>=40].copy()
    top["abs_rho"]=top.rho.abs()
    top=top.sort_values(["period","candidate","abs_rho","reference"],ascending=[True,True,False,True]).groupby(["period","candidate"]).head(3)
    summary={"legacy_features":len(names),"component_features":len(bn),"candidates":len(cn),"rows":len(df),"holdout_read":False,"top_pairs":json.loads(top.to_json(orient="records"))}
    (out/"path_redundancy_summary.json").write_text(json.dumps(summary,allow_nan=False,indent=2))
    print("PATH_REDUNDANCY_SUMMARY "+json.dumps(summary,allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a.add_argument("--private",type=Path,required=True)
    args=a.parse_args();run(args.data,args.out,args.private)
