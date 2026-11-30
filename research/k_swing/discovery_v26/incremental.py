import numpy as np
import pandas as pd
from .common import validate

def analyze(candidate,target,controls):
    z=validate(pd.concat([candidate.rename("__x"),target.rename("__y"),controls],axis=1))
    if not z.columns.is_unique:raise ValueError("Duplicate columns")
    rows=[]
    for day,g in z.groupby(level="date"):
        g=g.dropna()
        if len(g)<max(100,2*g.shape[1]):continue
        a=g.rank(pct=True).to_numpy()
        design=np.column_stack([np.ones(len(a)),a[:,2:]])
        if np.linalg.matrix_rank(design)<design.shape[1]:continue
        x,y=a[:,0],a[:,1]
        rx=x-design@np.linalg.lstsq(design,x,rcond=None)[0]
        ry=y-design@np.linalg.lstsq(design,y,rcond=None)[0]
        ic=np.corrcoef(rx,ry)[0,1] if min(np.std(rx),np.std(ry))>1e-12 else np.nan
        rows.append(dict(date=day,residual_ic=ic,raw_ic=np.corrcoef(x,y)[0,1],n=len(g)))
    return pd.DataFrame(rows,columns=["date","residual_ic","raw_ic","n"]).set_index("date")
