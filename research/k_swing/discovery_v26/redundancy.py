import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from .common import validate

def analyze(features):
    f=validate(features)
    if not f.columns.is_unique: raise ValueError("Duplicate features")
    mats=[]; counts=[]
    for _,g in f.groupby(level="date"):
        def safe_corr(x,y):
            if len(x)<100 or np.unique(x).size<2 or np.unique(y).size<2:return np.nan
            from scipy.stats import spearmanr
            return spearmanr(x,y).statistic
        mat=g.corr(method=safe_corr,min_periods=100)
        for col in g:
            if g[col].count()<100 or g[col].nunique()<2:mat.loc[col,col]=np.nan
        mats.append(mat.to_numpy())
        a=g.notna().to_numpy(dtype=np.int64)
        counts.append(a.T@a)
    stack=np.asarray(mats)
    med=np.ma.median(np.ma.masked_invalid(stack),axis=0).filled(np.nan)
    corr=pd.DataFrame(med,index=f.columns,columns=f.columns)
    coverage=f.notna().mean()
    dist=1-corr.abs().fillna(0).clip(0,1).to_numpy()
    np.fill_diagonal(dist,0)
    groups=fcluster(linkage(squareform(dist),method="complete"),.1,criterion="distance") if len(f.columns)>1 else [1]
    cluster=pd.Series(groups,index=f.columns)
    reps=[sorted(cluster[cluster==k].index,key=lambda x:(-coverage[x],x))[0] for k in sorted(set(groups))]
    return {"correlation":corr,"paired_counts":pd.DataFrame(np.sum(counts,axis=0),index=f.columns,columns=f.columns),"coverage":coverage,"cluster":cluster,"representatives":reps}
