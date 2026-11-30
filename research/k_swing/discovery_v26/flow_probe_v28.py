"""Availability probe only; no credentials, no bulk requests, no holdout."""
import json
from importlib.metadata import version
from pathlib import Path
import pandas as pd

def run():
    report={"status":"UNVERIFIED","requested_start":"2024-06-03","requested_end":"2024-06-07","holdout_read":False}
    try:
        from pykrx import stock
        report["pykrx_version"]=version("pykrx")
        f=stock.get_market_trading_value_by_date("20240603","20240607","005930")
        report["columns"]=[str(c) for c in f.columns]
        report["rows"]=len(f)
        report["missing_cells"]=int(f.isna().sum().sum())
        if len(f):
            dates=pd.to_datetime(f.index,errors="raise")
            if dates.hasnans or not dates.is_unique or dates.min()<pd.Timestamp("2024-06-03") or dates.max()>pd.Timestamp("2024-06-07"):raise ValueError("Unexpected date coverage")
            report["dates"]=[str(d.date()) for d in dates]
            report["status"]="SAMPLE_AVAILABLE_UNITS_AND_HISTORY_UNVERIFIED"
        else:report["status"]="EMPTY_RESPONSE"
    except Exception as exc:
        report["status"]="ACCESS_OR_SCHEMA_FAILURE"
        report["error_type"]=type(exc).__name__
    Path("flow_probe.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("FLOW_PROBE "+json.dumps(report,ensure_ascii=False),flush=True)

if __name__=="__main__":run()
