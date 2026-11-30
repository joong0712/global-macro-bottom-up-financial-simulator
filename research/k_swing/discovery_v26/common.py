import pandas as pd
import numpy as np

def validate(frame):
    if not isinstance(frame.index,pd.MultiIndex) or list(frame.index.names)!=["date","ticker"] or not frame.index.is_unique:
        raise ValueError("Expected unique date,ticker index")
    dates=pd.DatetimeIndex(frame.index.get_level_values("date"))
    if dates.isna().any() or ((dates.year<2019)|(dates.year>2022)).any():
        raise ValueError("Outside exploratory dates")
    return frame.replace([np.inf,-np.inf],np.nan).sort_index()

def daily_ic(x,y):
    z=validate(pd.concat([x.rename("x"),y.rename("y")],axis=1))
    def one(g):
        g=g.dropna()
        return g.x.corr(g.y,method="spearman") if len(g)>=100 and g.x.nunique()>1 and g.y.nunique()>1 else np.nan
    return z.groupby(level="date").apply(one)

def blocks(s):
    return [s.loc[(s.index.year>=a)&(s.index.year<=b)] for a,b in [(2019,2020),(2021,2022)]]
