"""Offline data acceptance checks, no credential access or external requests."""
import pandas as pd

def validate_external(frame,signals,source):
    if source not in ("DART","KIS_FLOW","KRX_FLOW"):raise ValueError("Unregistered source")
    required={"security_id","observed_date","available_date","revision_id","source_ref","value"}
    if not required.issubset(frame.columns):raise ValueError("Missing provenance fields")
    f=frame.copy()
    for k in ("observed_date","available_date"):
        f[k]=pd.to_datetime(f[k],errors="raise")
        if f[k].isna().any() or not f[k].dt.year.between(2017,2024).all():
            raise ValueError("Invalid or held-out source date")
    if f.empty or f[["security_id","revision_id","source_ref","value"]].isna().any().any():
        raise ValueError("Missing provenance or value")
    if (f.available_date<f.observed_date).any():raise ValueError("Impossible availability")
    if f.duplicated(["security_id","observed_date","available_date","revision_id"]).any():
        raise ValueError("Duplicate source revision")
    d=pd.DatetimeIndex(signals)
    if d.empty or d.hasnans or not d.is_unique or not d.is_monotonic_increasing or not ((d.year>=2019)&(d.year<=2024)).all():
        raise ValueError("Invalid development calendar")
    # Date-only releases are conservatively usable at the next session, never the same day.
    j=d.searchsorted(f.available_date,side="right")
    f["first_usable_session"]=pd.NaT
    ok=j<len(d)
    f.loc[ok,"first_usable_session"]=d[j[ok]].to_numpy()
    return f
