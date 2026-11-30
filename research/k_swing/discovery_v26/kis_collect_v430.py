"""Local read-only KIS collector. No orders, no credential logs, no uploads."""
import argparse,os,time,json
from pathlib import Path
from itertools import product
import pandas as pd
import numpy as np
import requests
from ..pipeline import panel,config
from .dante_intraday_v430 import simulate

FIELDS={"stck_oprc":"open","stck_hgpr":"high","stck_lwpr":"low","stck_prpr":"close","cntg_vol":"volume"}
COLS=list(FIELDS.values())

class KIS:
    def __init__(self,mode):
        self.base="https://openapi.koreainvestment.com:9443" if mode=="real" else "https://openapivts.koreainvestment.com:29443"
        self.key=os.environ.get("KIS_APP_KEY");self.secret=os.environ.get("KIS_APP_SECRET")
        if not self.key or not self.secret:raise RuntimeError("Set KIS_APP_KEY and KIS_APP_SECRET locally")
        self.s=requests.Session();self.interval=1.1 if mode=="paper" else .2
        token=os.environ.get("KIS_ACCESS_TOKEN")
        if not token:
            q=self.s.post(self.base+"/oauth2/tokenP",json={"grant_type":"client_credentials","appkey":self.key,"appsecret":self.secret},timeout=20)
            if not q.ok:raise RuntimeError("KIS token request failed")
            token=q.json().get("access_token")
        if not token:raise RuntimeError("KIS access token missing")
        self.headers={"authorization":"Bearer "+token,"appkey":self.key,"appsecret":self.secret,"tr_id":"FHKST03010230","custtype":"P"}
    def page(self,code,day,hour):
        for attempt in range(3):
            time.sleep(self.interval)
            try:
                q=self.s.get(self.base+"/uapi/domestic-stock/v1/quotations/inquire-time-dailychartprice",headers=self.headers,params={"FID_COND_MRKT_DIV_CODE":"J","FID_INPUT_ISCD":code,"FID_INPUT_DATE_1":day,"FID_INPUT_HOUR_1":hour,"FID_PW_DATA_INCU_YN":"N","FID_FAKE_TICK_INCU_YN":""},timeout=20)
                if q.status_code in (401,403):raise RuntimeError("KIS authorization failed")
                if q.ok:
                    a=q.json()
                    if str(a.get("rt_cd"))=="0":return a.get("output2",[])
                if q.status_code==429 or q.status_code>=500 or (q.ok and a.get("msg_cd")=="EGW00201"):time.sleep(2**attempt);continue
                raise RuntimeError("KIS query rejected")
            except requests.RequestException:
                time.sleep(2**attempt)
        raise RuntimeError("KIS query retry limit")
    def fetch(self,code,day):
        hour="153000";rows=[]
        for _ in range(6):
            a=self.page(code,day,hour)
            if not a:break
            if any(x["stck_bsop_date"]!=day for x in a):raise ValueError("Wrong response date")
            rows+=a;earliest=min(x["stck_cntg_hour"] for x in a)
            if earliest<="090000":break
            nxt=(pd.Timestamp(day+" "+earliest[:2]+":"+earliest[2:4]+":"+earliest[4:])-pd.Timedelta(minutes=1)).strftime("%H%M%S")
            if nxt>=hour:raise ValueError("Nonprogressing pagination")
            hour=nxt
        return normalize(rows,day)

def normalize(rows,day):
    if not rows:raise ValueError("No source bars")
    a=pd.DataFrame(rows)
    if not a.stck_bsop_date.eq(day).all():raise ValueError("Wrong date")
    a["timestamp"]=pd.to_datetime(a.stck_bsop_date+a.stck_cntg_hour,format="%Y%m%d%H%M%S")
    a=a.rename(columns=FIELDS).set_index("timestamp")[COLS].sort_index()
    for k in COLS:a[k]=pd.to_numeric(a[k],errors="raise")
    if a.index.duplicated().any():raise ValueError("Duplicate minutes")
    if not np.isfinite(a).all().all() or (a[COLS[:4]]<=0).any().any() or (a.volume<0).any() or (a.high<a[["open","close"]].max(axis=1)).any() or (a.low>a[["open","close"]].min(axis=1)).any():raise ValueError("Invalid OHLCV")
    expected=pd.date_range(pd.Timestamp(day)+pd.Timedelta(hours=9),periods=380,freq="min")
    regular=a.loc[a.index.isin(expected)]
    if not regular.index.equals(expected):raise ValueError("Missing continuous-session minute(s)")
    return a

def aggregate(a,day,code,prev_close,prev_sma5,turn,expected_close,expected_volume):
    if a.index.duplicated().any():raise ValueError("Duplicate cache minutes")
    expected=pd.date_range(pd.Timestamp(day)+pd.Timedelta(hours=9),periods=380,freq="min")
    auction=pd.Timestamp(day)+pd.Timedelta(hours=15,minutes=30)
    if not a.index.equals(expected.append(pd.DatetimeIndex([auction]))):raise ValueError("Unexpected minute calendar")
    if not np.isfinite(a).all().all() or (a[COLS[:4]]<=0).any().any() or (a.volume<0).any() or (a.high<a[["open","close"]].max(axis=1)).any() or (a.low>a[["open","close"]].min(axis=1)).any():raise ValueError("Invalid cache OHLCV")
    if a.loc[auction,"close"]!=expected_close or a.volume.sum()!=expected_volume:raise ValueError("Daily close/volume reconciliation failed")
    z=a.loc[expected].resample("5min",label="left",closed="left").agg(dict(open="first",high="max",low="min",close="last",volume="sum"))
    if len(z)!=76:raise ValueError("5m coverage")
    z=z.reset_index(names="timestamp");z["code"]=code;z["prev_close"]=prev_close;z["prev_sma5"]=prev_sma5;z["prev_turnover20"]=turn
    return z

def run(root,cache,out,mode,start,end,top):
    files=[root/f"marcap-{y}.parquet" for y in (2024,2025,2026)]
    raw=panel.read_marcap(files,allow_holdout=True)
    raw=raw.loc[raw.Date<=pd.Timestamp("2026-11-26")]
    p=panel.build_panel(raw);e=panel.universe(p,config.PRIMARY).shift(1,fill_value=False)
    t=panel.average_turnover(p).shift(1)
    c=p.close.shift(1);m=p.close.rolling(5,min_periods=5).mean().shift(1)
    days=p.sessions[(p.sessions>=pd.Timestamp(start))&(p.sessions<=pd.Timestamp(end))]
    if not len(days) or days[0].year!=2026 or pd.Timestamp(end)>p.sessions[-1]:raise ValueError("Unsupported dates")
    cache.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    client=None;parts=[];missing=[];requested=0;coverage=[]
    for day in days:
        # Ex-ante liquidity universe; no same-day return or amount sorting.
        codes=t.loc[day].where(e.loc[day]).dropna().sort_values(ascending=False,kind="stable").head(top).index
        daily=[];failed=[]
        for code in codes:
            code=str(code);requested+=1;key=day.strftime("%Y%m%d")
            path=cache/f"{key}-{code}.parquet"
            try:
                if path.exists():a=pd.read_parquet(path)
                else:
                    if client is None:client=KIS(mode)
                    a=client.fetch(code,key)
                z=aggregate(a,key,code,c.loc[day,code],m.loc[day,code],t.loc[day,code],p.close.loc[day,code],p.volume.loc[day,code])
                if not path.exists():
                    tmp=path.with_suffix(".tmp");a.to_parquet(tmp);tmp.replace(path)
                daily.append(z)
            except ValueError as err:
                failed.append(dict(day=key,code=code,reason=str(err)))
            except RuntimeError:
                raise
        missing+=failed
        # Never silently run on the subset of successfully fetched stocks.
        if not failed and daily:parts.extend(daily)
        coverage.append(dict(day=str(day.date()),requested=len(codes),valid=len(daily),included=bool(not failed and daily)))
    report=dict(requested_symbol_days=requested,complete_symbol_days=requested-len(missing),coverage=coverage,missing=missing,source="KIS KRX J",results={},status="no_complete_days")
    if parts:
        a=pd.concat(parts,ignore_index=True)
        a.to_parquet(out/"verified_5m.parquet",index=False)
        report["status"]="complete" if not missing else "partial_complete_days_only_not_representative"
        for pat,stop,target in product(("odori","gap_odori","256_cross","256_support"),(.01,.02),(.01,.02,.03)):
            tag=f"{pat}:{stop}:{target}"
            try:
                res=simulate(a,pat,stop,target);trades=res.pop("trades")
                pd.DataFrame(trades).to_csv(out/(tag.replace(":","_")+"_trades.csv"),index=False)
                report["results"][tag]=res
            except ValueError as exc:report["results"][tag]={"status":"invalid","reason":str(exc)}
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False,default=lambda v:v.item()))
    print(json.dumps({k:v for k,v in report.items() if k not in ("missing","coverage")},default=lambda v:v.item()))

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--daily",type=Path,required=True);a.add_argument("--cache",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--mode",choices=("real","paper"),default="paper");a.add_argument("--start",default="2026-11-02");a.add_argument("--end",default="2026-11-26");a.add_argument("--top",type=int,default=30)
    x=a.parse_args()
    if not 1<=x.top<=300:raise ValueError("Invalid universe size")
    run(x.daily,x.cache,x.out,x.mode,x.start,x.end,x.top)
