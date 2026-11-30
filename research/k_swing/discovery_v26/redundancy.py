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
        mats.append(g.corr(method="spearman",min_periods=100).to_numpy())
        a=g.notna().to_numpy(dtype=np.int64)
        counts.append(a.T@a)
    corr=pd.DataFrame(np.nanmedian(mats,axis=0),index=f.columns,columns=f.columns)
    coverage=f.notna().mean()
    dist=1-corr.abs().fillna(0).clip(0,1).to_numpy()
    np.fill_diagonal(dist,0)
    groups=fcluster(linkage(squareform(dist),method="complete"),.1,criterion="distance") if len(f.columns)>1 else [1]
    cluster=pd.Series(groups,index=f.columns)
    reps=[sorted(cluster[cluster==k].index,key=lambda x:(-coverage[x],x))[0] for k in sorted(set(groups))]
    return {"correlation":corr,"paired_counts":pd.DataFrame(np.sum(counts,axis=0),index=f.columns,columns=f.columns),"coverage":coverage,"cluster":cluster,"representatives":reps}
