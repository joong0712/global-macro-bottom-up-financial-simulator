import pandas as pd
from .common import validate

def analyze(features, target):
    f=validate(features)
    y=validate(target.rename("target").to_frame()).target.reindex(f.index)
    rows=[]
    for a,b in [(2019,2020),(2021,2022)]:
        mask=f.index.get_level_values("date").year
        x=f.loc[(mask>=a)&(mask<=b)]
        t=y.reindex(x.index)
        for name,sel in [("up",t>=.05),("down",t<=-.05),("middle",(t>-.05)&(t<.05)),("missing",t.isna())]:
            g=x.loc[sel]
            for col in x:
                rows.append(dict(period=f"{a}-{b}",group=name,feature=col,rows=len(g),valid=int(g[col].count()),mean=g[col].mean(),median=g[col].median()))
    return pd.DataFrame(rows)
