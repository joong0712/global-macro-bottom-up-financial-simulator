"""V35 fixed 3% stop / 5% target research-only daily proxy."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..pipeline import config
from ..pipeline.panel import Panel


@dataclass
class Position:
    sleeve: int
    code: str
    col: int
    signal_date: pd.Timestamp
    entry_idx: int
    planned_exit_idx: int
    units: float
    entry_adj_open: float
    cost_basis: float
    slip: float
    value: float
    pending_stop: bool = False


@dataclass
class Result:
    daily: pd.DataFrame            # account and benchmark daily returns
    trades: pd.DataFrame
    counters: dict = field(default_factory=dict)


def _arrays(panel: Panel):
    scale = panel.factor.cumprod()
    return {
        "open": panel.open.to_numpy(),
        "close": panel.close.to_numpy(),
        "base": panel.base.to_numpy(),
        "volume": panel.volume.to_numpy(),
        "adj_open": panel.open.div(scale).to_numpy(),
        "adj_close": panel.close.div(scale).to_numpy(),
        "adj_low": panel.low.div(scale).to_numpy(),
        "adj_high": panel.high.div(scale).to_numpy(),
    }


def run(panel: Panel, picks: dict[pd.Timestamp, list[str]], horizon: int,
        signal_start: str, signal_end: str, eligible: pd.DataFrame,
        avg_turnover: pd.DataFrame, settings: config.Settings,
        data_end: pd.Timestamp | None = None, *, research_end: str = "2022-12-31", stop: float | None = None) -> Result:
    if stop != .03:raise ValueError("V35 requires fixed .03 stop")
    sessions = panel.sessions
    data_end = sessions[-1] if data_end is None else pd.Timestamp(data_end)
    if research_end not in ("2022-12-31", "2024-12-31"):
        raise ValueError("Unregistered research end")
    limit = pd.Timestamp(research_end)
    if data_end > limit or sessions[-1] > limit:
        raise ValueError("Research dates exceed registered development window")
    start, end = pd.Timestamp(signal_start), pd.Timestamp(signal_end)
    if not (2019 <= start.year <= end.year <= limit.year and (start.year-2019)//2 == (end.year-2019)//2 == (data_end.year-2019)//2 and start <= end <= data_end):
        raise ValueError("Signal and exit must stay in one research block")
    if not sessions.is_unique or not sessions.is_monotonic_increasing or sessions.hasnans:
        raise ValueError("Invalid sessions")
    for frame in (eligible,avg_turnover):
        if not frame.index.equals(sessions) or not frame.columns.equals(panel.close.columns):
            raise ValueError("Unaligned execution inputs")
    if horizon < 1 or settings.top_n < 1:
        raise ValueError("Invalid horizon or allocation")
    last_data_idx = int(sessions.searchsorted(data_end, side="right") - 1)
    a = _arrays(panel)
    col_of = {code: i for i, code in enumerate(panel.close.columns)}
    turnover = avg_turnover.to_numpy()

    in_range = np.where((sessions >= pd.Timestamp(signal_start)) & (sessions <= pd.Timestamp(signal_end)))[0]
    # Keep only signals whose planned exit lies inside available data.
    in_range = in_range[in_range + horizon <= last_data_idx]
    if len(in_range) == 0:
        raise ValueError("no signal sessions in range")
    first_sig, last_sig = int(in_range[0]), int(in_range[-1])
    # End at last planned exit; do not manufacture fills.
    window_end = last_sig + horizon

    sleeves_cash = np.full(horizon, 1.0 / horizon)
    positions: list[Position] = []
    trades: list[dict] = []
    counters = {"signals": 0, "slots": 0, "filled": 0, "blocked_entry": 0,
                "delayed_exit": 0, "unresolved_positions": 0, "stop_triggers": 0,
                "stop_gap": 0, "stop_deferred": 0, "stop_exits": 0, "stop_beyond_threshold": 0, "target_exits":0, "ambiguous_bars":0,"target_blocked":0}
    daily_rows = []
    prev_value = 1.0
    cm = 0.0 if settings.zero_cost else settings.cost_multiplier
    commission = config.COMMISSION * cm

    elig = eligible.to_numpy()
    adj_close = a["adj_close"]
    with np.errstate(divide="ignore",invalid="ignore"):
        ret_cc = adj_close[1:] / adj_close[:-1] - 1  # ret_cc[d-1] = return on day d

    d = first_sig + 1
    while True:
        if d > last_data_idx:
            break
        date = sessions[d]
        tax = 0.0 if settings.zero_cost else config.sell_tax(date)
        # 1) Entries at today's open for yesterday's signal.
        sig = d - 1
        if first_sig <= sig <= last_sig:
            sleeve = (sig - first_sig) % horizon
            codes = picks.get(sessions[sig], [])
            if len(codes) > settings.top_n or len(set(codes)) != len(codes):
                raise ValueError("Duplicate or excess picks")
            counters["signals"] += 1
            slots = settings.top_n
            alloc = sleeves_cash[sleeve] / slots if slots else 0.0
            for code in codes:
                c = col_of[code]
                counters["slots"] += 1
                o, b, v = a["open"][d, c], a["base"][d, c], a["volume"][d, c]
                if alloc <= 0 or not elig[sig,c] or not (v > 0 and o > 0 and b > 0 and np.isfinite(a["adj_open"][d,c]) and a["adj_open"][d,c] > 0 and np.isfinite(turnover[sig,c])) or o / b - 1 >= config.LIMIT_BAND:
                    counters["blocked_entry"] += 1
                    continue
                slip = config.slippage(turnover[sig, c]) * cm
                price = a["adj_open"][d, c] * (1 + slip) * (1 + commission)
                units = alloc / price
                sleeves_cash[sleeve] -= alloc
                positions.append(Position(sleeve, code, c, sessions[sig], d, sig + horizon, units,
                                          a["adj_open"][d, c], alloc, slip, alloc))
                counters["filled"] += 1
        # 2) Mark to market at today's close.
        for p in positions:
            px = adj_close[d, p.col]
            if np.isfinite(px) and px > 0 and a["volume"][d, p.col] > 0:
                p.value = p.units * px
        # 3) Exits at today's close.
        keep = []
        for p in positions:
            exit_now, reason = False, "planned"
            c,b=p.col,a["base"][d,p.col]
            raw_open,raw_close=a["open"][d,c],a["close"][d,c]
            op,lo,cl=a["adj_open"][d,c],a["adj_low"][d,c],a["adj_close"][d,c]
            hi=a["adj_high"][d,c]
            traded=a["volume"][d,c]>0 and b>0 and raw_open>0 and raw_close>0 and np.isfinite([op,lo,cl,hi]).all() and min(op,lo,cl)>0 and hi>=max(op,cl) and lo<=min(op,cl)
            locked=traded and (raw_open/b-1<=-config.LIMIT_BAND or raw_close/b-1<=-config.LIMIT_BAND)
            if stop is not None:
                threshold=p.entry_adj_open*(1-stop)
                if p.pending_stop:
                    if traded and not locked:
                        exit_now=True;reason="stop_deferred";p.value=p.units*op
                elif traded:
                    target=p.entry_adj_open*1.05
                    open_stop=op<=threshold
                    open_target=op>=target
                    stop_hit=open_stop or (not open_target and lo<=threshold)
                    target_hit=not stop_hit and (open_target or hi>=target)
                    if stop_hit:
                        counters["stop_triggers"]+=1
                        if open_stop:counters["stop_gap"]+=1
                        elif hi>=target:counters["ambiguous_bars"]+=1
                        if locked:
                            p.pending_stop=True;counters["stop_deferred"]+=1
                        else:
                            exit_now=True;reason="stop_gap" if open_stop else "stop_touch"
                            p.value=p.units*min(op,threshold)
                    elif target_hit:
                        if locked:counters["target_blocked"]+=1
                        else:
                            exit_now=True;reason="target";p.value=p.units*target
            if not exit_now and not p.pending_stop and d >= p.planned_exit_idx:
                traded_close=a["volume"][d,c]>0 and raw_close>0 and b>0 and np.isfinite(cl) and cl>0
                locked_close=b>0 and raw_close/b-1<=-config.LIMIT_BAND
                if traded_close and not locked_close and not locked:
                    exit_now=True;reason="planned" if d==p.planned_exit_idx else "delayed"
            if not exit_now:
                keep.append(p)
                continue
            proceeds = p.value * (1 - p.slip) * (1 - commission - tax)
            sleeves_cash[p.sleeve] += proceeds
            if reason == "delayed":
                counters["delayed_exit"] += 1
            gross_exit_px = p.value / p.units
            if reason.startswith("stop"):
                counters["stop_exits"]+=1
                if gross_exit_px/p.entry_adj_open-1 < -stop-1e-10:counters["stop_beyond_threshold"]+=1
            if reason=="target":counters["target_exits"]+=1
            trades.append({
                "signal_date": p.signal_date, "code": p.code, "entry_date": sessions[p.entry_idx],
                "exit_date": date, "sessions_held": d - p.entry_idx + 1, "exit_reason": reason,
                "gross_return": gross_exit_px / p.entry_adj_open - 1,
                "net_return": proceeds / p.cost_basis - 1,
            })
        positions = keep
        # 4) Account value and benchmark.
        value = float(sleeves_cash.sum() + sum(p.value for p in positions))
        invested = float(sum(p.value for p in positions)) / value if value > 0 else 0.0
        prior = elig[d - 1]
        r = ret_cc[d - 1][prior]
        r = r[np.isfinite(r)]
        bench = float(r.mean()) if len(r) else np.nan
        daily_rows.append({"date": date, "strategy": value / prev_value - 1,
                           "benchmark": bench, "invested": invested,
                           "marked_nav": value, "cash": float(sleeves_cash.sum()),
                           "unresolved_mark": float(sum(p.value for p in positions if d >= p.planned_exit_idx))})
        prev_value = value
        if d >= window_end:
            break
        d += 1

    daily = pd.DataFrame(daily_rows).set_index("date")
    daily["excess"] = daily["strategy"] - daily["benchmark"]
    counters["unresolved_positions"] = len(positions)
    counters["terminal_marked_nav"] = float(prev_value)
    counters["terminal_cash_only_nav"] = float(sleeves_cash.sum())
    counters["terminal_unresolved_mark"] = float(sum(p.value for p in positions))
    return Result(daily=daily, trades=pd.DataFrame(trades), counters=counters)
