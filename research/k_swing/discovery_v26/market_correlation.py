"""Track A and descriptive Track B: pinned market data, no holdout input."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from ..pipeline import panel, config
from ..factors import compute_symbol_factors
from ..indicators_expanded import compute_indicators

YEARS=tuple(range(2017,2023))

def load_market(root):
    files=sorted(root.glob("*.parquet"))
    expected=[root/f"marcap-{y}.parquet" for y in YEARS]
    if files!=expected:
        raise ValueError("Only exact annual 2017-2022 parquet files permitted")
    frames=[]
    for year,path in zip(YEARS,files):
        raw=pd.read_parquet(path,columns=list(panel.RAW_COLUMNS))
        dates=pd.to_datetime(raw.Date,errors="raise")
        if raw.empty or dates.isna().any() or not dates.dt.year.eq(year).all():
            raise ValueError("Annual file date mismatch")
        raw["Date"]=dates.dt.normalize()
        raw=raw.loc[raw.Market.isin(["KOSPI","KOSDAQ"])].copy()
        raw["Code"]=raw.Code.astype(str)
        frames.append(raw)
    raw=pd.concat(frames,ignore_index=True)
    if raw.duplicated(["Date","Code"]).any():
        raise ValueError("Duplicate market rows")
    return panel.build_panel(raw)

def daily_spearman(x,minimum=100):
    """Exact pairwise-complete ranks, grouped by identical finite masks."""
    x=np.asarray(x,dtype=float)
    ok=np.isfinite(x)
    groups={}
    for j in range(x.shape[1]):
        groups.setdefault(ok[:,j].tobytes(),[]).append(j)
    groups=list(groups.values())
    corr=np.full((x.shape[1],x.shape[1]),np.nan)
    counts=ok.astype(np.int64).T@ok.astype(np.int64)
    def normalized(a):
        a=rankdata(a,axis=0)
        a-=a.mean(axis=0)
        norm=np.sqrt((a*a).sum(axis=0))
        return np.divide(a,norm,out=np.full_like(a,np.nan),where=norm>0)
    for i,g in enumerate(groups):
        for h in groups[i:]:
            mask=ok[:,g[0]] & ok[:,h[0]]
            if mask.sum()<minimum:continue
            a=normalized(x[np.ix_(mask,g)])
            z=a if g is h else normalized(x[np.ix_(mask,h)])
            block=np.clip(a.T@z,-1,1)
            corr[np.ix_(g,h)]=block
            corr[np.ix_(h,g)]=block.T
    return corr,counts

def run(root,out,private):
    p=load_market(root)
    eligible=panel.universe(p,config.PRIMARY)
    dates=p.sessions[p.sessions.year>=2019]
    codes=eligible.columns[eligible.loc[dates].any()]
    if len(dates)==0 or len(codes)<100:raise ValueError("Insufficient historical universe")
    # Forward-only adjustment: no future corporate action enters earlier features.
    scale=p.factor.cumprod()
    from .market_patterns import prepare_labels,array_labels,summarize
    e=eligible.loc[dates,codes]
    op=p.open.loc[dates,codes]/scale.loc[dates,codes]
    cl=(p.close.where(p.traded)).loc[dates,codes]/scale.loc[dates,codes]
    prepared=prepare_labels(op,cl,e)
    print(f"Track B preflight: {len(prepared[3])} unique ordered sessions; {prepared[2].sum()} eligible rows",flush=True)
    del e,op,cl
    private.mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    cube=None; names=None
    for j,code in enumerate(codes):
        traded=p.traded[code]
        bars=pd.DataFrame({k:getattr(p,k)[code]/scale[code] for k in ("open","high","low","close")})
        bars["volume"]=p.volume[code]
        bars["turnover"]=p.amount[code]
        bars=bars.where(traded,axis=0)
        f=pd.concat([compute_symbol_factors(bars).add_prefix("legacy__"),compute_indicators(bars).add_prefix("ta__")],axis=1)
        # Preserve dimensionless protocol: normalize absolute AO and undo arbitrary
        # causal price scale in force index (raw turnover remains KRW).
        f["ta__awesome_5_34"]=f["ta__awesome_5_34"]/bars.close
        f["ta__force_index_13_normalized"]*=scale[code]
        f=f.loc[dates].where(eligible.loc[dates,code],axis=0).replace([np.inf,-np.inf],np.nan)
        if cube is None:
            names=list(f.columns)
            if len(names)!=188 or len(set(names))!=188:raise ValueError(f"Unexpected feature count {len(names)}")
            cube=np.lib.format.open_memmap(private/"features.npy",mode="w+",dtype="float64",shape=(len(dates),len(codes),len(names)))
        if list(f.columns)!=names:raise ValueError("Feature schema drift")
        cube[:,j,:]=f.to_numpy()
        if j%100==0:print(f"features {j+1}/{len(codes)}",flush=True)
    cube.flush()
    matrices=np.lib.format.open_memmap(private/"daily_corr.npy",mode="w+",dtype="float64",shape=(len(dates),len(names),len(names)))
    paired=np.zeros((len(names),len(names)),dtype=np.int64)
    coverage=np.zeros(len(names),dtype=np.int64)
    valid_days=np.zeros_like(paired)
    eligible_rows=int(eligible.loc[dates,codes].to_numpy().sum())
    def day(i):return daily_spearman(cube[i])
    # Bounded batches avoid buffering the whole daily correlation cube in RAM.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(dates),16):
            for i,(corr,count) in zip(range(start,min(start+16,len(dates))),pool.map(day,range(start,min(start+16,len(dates))))):
                matrices[i]=corr; paired+=count; coverage+=np.diag(count); valid_days+=np.isfinite(corr)
            if start%128==0:print(f"correlation {start}/{len(dates)}",flush=True)
    def aggregate(indices):
        a=np.empty((len(names),len(names)))
        for i in range(len(names)):
            a[i]=np.ma.median(np.ma.masked_invalid(matrices[indices,i,:]),axis=0).filled(np.nan)
        return a
    corr=aggregate(slice(None))
    dist=1-np.nan_to_num(np.abs(corr),nan=0).clip(0,1)
    np.fill_diagonal(dist,0)
    groups=fcluster(linkage(squareform(dist,checks=False),method="complete"),.1,criterion="distance")
    cov=coverage/eligible_rows
    reps=[min((i for i in range(len(names)) if groups[i]==k),key=lambda i:(-cov[i],names[i])) for k in sorted(set(groups))]
    pd.DataFrame(corr,index=names,columns=names).to_csv(out/"correlation.csv")
    pd.DataFrame(paired,index=names,columns=names).to_csv(out/"paired_counts.csv")
    pd.DataFrame(valid_days,index=names,columns=names).to_csv(out/"valid_days.csv")
    pd.DataFrame({"feature":names,"coverage":cov,"cluster":groups,"representative":[i in reps for i in range(len(names))]}).to_csv(out/"clusters.csv",index=False)
    for label,mask in [("2019_2020",dates.year<=2020),("2021_2022",dates.year>=2021)]:
        pd.DataFrame(aggregate(np.flatnonzero(mask)),index=names,columns=names).to_csv(out/f"correlation_{label}.csv")
    pairs=sorted([(abs(corr[i,j]),i,j) for i in range(len(names)) for j in range(i) if np.isfinite(corr[i,j])],reverse=True)
    meta={"status":"TRACK_A_ONLY","source_ref":config.MARCAP_REF,"input_years":list(YEARS),"signal_years":[2019,2020,2021,2022],"sessions":len(dates),"tickers_ever_eligible":len(codes),"eligible_rows":eligible_rows,"features":len(names),"clusters":len(reps),"defined_pairs":len(pairs),"pairs_abs_ge_0_9":int(sum(v>=.9 for v,_,_ in pairs)),"top_pairs":[{"a":names[i],"b":names[j],"rho":float(corr[i,j]),"valid_days":int(valid_days[i,j])} for _,i,j in pairs[:20]],"representatives":[names[i] for i in reps],"adjustment":"provisional causal KRX base-price ratios; raw volume not split-adjusted","feature_transforms":["AO divided by causal close","force index rescaled to raw KRW price units"],"forward_labels_read":False,"holdout_read":False}
    (out/"summary.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(json.dumps(meta),flush=True)
    def study(h):
        y=array_labels(*prepared,h)
        return summarize(cube,names,y,prepared[2],prepared[3],h)
    # Two bounded workers keep aggregate-only outputs and memory use controlled.
    with ThreadPoolExecutor(max_workers=2) as pool:
        result=pd.concat(list(pool.map(study,(1,3,5,10,20))),ignore_index=True)
    result.to_csv(out/"patterns.csv",index=False)
    counts=result[["period","horizon","group","eligible_rows","group_rows"]].drop_duplicates()
    counts.to_csv(out/"pattern_counts.csv",index=False)
    print("TRACK_B_COUNTS "+counts.to_json(orient="records"),flush=True)
    from .followup_v26 import run as run_followup
    run_followup(p,scale,dates,codes,eligible,cube,names,reps,prepared,out)

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--data",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a.add_argument("--private",type=Path,required=True)
    args=a.parse_args();run(args.data,args.out,args.private)
