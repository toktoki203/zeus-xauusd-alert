"""Bitget sole BTC research feed: closed BTCUSDT USDT-futures trade OHLCV.

Official public API:
https://www.bitget.com/docs/catalog/market/market-data
https://www.bitget.com/docs/catalog/market/derivatives
Candle volumes are base coin + quote turnover, not contract count. Historical
OI is a separate base/quote series stamped at period end; exact close matching
(no forward-fill), and absence does not imply a fake pump.
"""
from datetime import datetime, timezone, timedelta
import math
import numpy as np
import pandas as pd
import requests
from zeus_feed_errors import FeedFailure, provider_failure

BASE="https://api.bitget.com/api/v3/market/"
SYMBOL="BTCUSDT"
CATEGORY="USDT-FUTURES"
STEP_MS=900_000
MIN_BARS=325
TARGET_BARS=1000


def _get(endpoint,stage,**params):
    try:
        res=requests.get(BASE+endpoint,params=params,timeout=12)
    except requests.Timeout:
        raise FeedFailure("NETWORK_TIMEOUT",stage=stage) from None
    except requests.RequestException:
        raise FeedFailure("NETWORK_UNREACHABLE",stage=stage) from None
    status=res.status_code
    if status>=400:
        raise provider_failure("BITGET",stage=stage,http_status=status)
    try:
        doc=res.json()
    except (ValueError,TypeError):
        raise FeedFailure("RESPONSE_INVALID",stage=stage) from None
    if not isinstance(doc,dict):
        raise FeedFailure("RESPONSE_INVALID",stage=stage)
    code=doc.get("code")
    if code!="00000":
        raise provider_failure("BITGET",stage=stage,code=code,http_status=status)
    return doc.get("data")


def _candle_page(endpoint,**kwargs):
    stage="LATEST" if endpoint=="candles" else "HISTORY"
    data=_get(endpoint,stage,category=CATEGORY,symbol=SYMBOL,interval="15m",type="market",**kwargs)
    if not isinstance(data,list):
        raise FeedFailure("RESPONSE_INVALID",stage=stage)
    return data


def _parse_rows(rows,deadline):
    out={}
    try:
        for row in rows:
            if len(row)!=7: raise ValueError
            start=int(row[0]); end=start+STEP_MS
            if start%STEP_MS: raise ValueError
            if end>deadline: continue
            vals=tuple(float(x) for x in row[1:])
            if not all(math.isfinite(x) for x in vals) or min(vals[:4])<=0 or min(vals[4:])<0: raise ValueError
            if vals[1]<max(vals[0],vals[2],vals[3]) or vals[2]>min(vals[0],vals[1],vals[3]): raise ValueError
            if start in out and out[start]!=vals: raise ValueError
            out[start]=vals
    except (ValueError,TypeError,IndexError,OverflowError):
        raise FeedFailure("INVALID_CANDLES",stage="VALIDATION") from None
    return out


def candles(t):
    # Bitget REST current candle can change. Require UTC boundary +45 seconds,
    # never treat an open/incomplete bar as confirmed. No confirm flag exists.
    deadline=int(pd.Timestamp(t-timedelta(seconds=45)).timestamp()*1000)
    raw=_candle_page("candles",limit=100)  # exact GitHub runner-proven limit
    rows=_parse_rows(raw,deadline)
    if not rows: raise FeedFailure("INSUFFICIENT_HISTORY",stage="LATEST")
    for _ in range(10):
        if len(rows)>=TARGET_BARS: break
        earliest=min(rows)
        new=_parse_rows(_candle_page("history-candles",limit=100,endTime=earliest),deadline)
        # Some APIs include the boundary row; reject inconsistent duplicate,
        # and only extend strictly older, never skip silently over a gap.
        for key,val in new.items():
            if key in rows and rows[key]!=val: raise FeedFailure("INVALID_CANDLES",stage="VALIDATION")
        older={k:v for k,v in new.items() if k<earliest}
        if not older: break
        rows.update(older)
    if len(rows)<MIN_BARS: raise FeedFailure("INSUFFICIENT_HISTORY",stage="VALIDATION")
    f=pd.DataFrame.from_dict(rows,orient="index",columns=["open","high","low","close","volume","quote_volume"]).sort_index().tail(TARGET_BARS)
    f.index=pd.to_datetime(f.index+STEP_MS,unit="ms",utc=True)
    f.index=f.index.as_unit("ns")
    if (np.diff(f.index.asi8)!=STEP_MS*10**6).any(): raise FeedFailure("CANDLE_GAPS",stage="VALIDATION")
    return f


def attach_oi(f,t):
    """Get one recent OI page. Strict timestamp match; no gap imputation."""
    f=f.copy()
    f["oi_base"]=np.nan;f["oi_quote"]=np.nan
    try:
        data=_get("open-interest-history","HISTORY",symbol=SYMBOL,period="15m")
        # This is the local first-observed time for this fetch, not a claim
        # about when historical published OI originally became available.
        f.attrs["oi_observed_at"]=datetime.now(timezone.utc).isoformat()
        if not isinstance(data,dict) or not isinstance(data.get("list"),list): raise ValueError
        accepted={}
        for row in data["list"]:
            if row.get("symbol")!=SYMBOL: raise ValueError
            ms=int(row["timestamp"])
            if ms%STEP_MS: raise ValueError
            stamp=pd.to_datetime(ms,unit="ms",utc=True)
            if stamp>pd.Timestamp(t) or stamp>f.index[-1]: continue
            base=float(row["openInterest"])
            quote=float(row["openInterestValue"])
            if not math.isfinite(base) or not math.isfinite(quote) or min(base,quote)<0: raise ValueError
            pair=(base,quote)
            if stamp in accepted and accepted[stamp]!=pair: raise ValueError
            accepted[stamp]=pair
        for stamp,pair in accepted.items():
            if stamp in f.index:
                f.loc[stamp,["oi_base","oi_quote"]]=pair
        f.attrs["oi_status"]="AVAILABLE" if f.oi_base.notna().any() else "UNAVAILABLE"
    except (FeedFailure,ValueError,TypeError,KeyError,AttributeError,OverflowError):
        f["oi_base"]=np.nan;f["oi_quote"]=np.nan
        f.attrs["oi_status"]="UNAVAILABLE"
    return f


def evidence(f,closed_at=None,minutes=15):
    """Price/OI observation only; no causality claim or fake-pump confirmation."""
    out={"status":"UNAVAILABLE", "source":"Bitget BTCUSDT historical OI", "fake_pump_confirmed":False,
         "first_observed_in_fetch_at":f.attrs.get("oi_observed_at"),
         "availability_at_historical_decision":"UNVERIFIED", "causal_entry_feature":False}
    if f.empty or not {"oi_base","oi_quote"}.issubset(f.columns):return out
    stamp=f.index[-1] if closed_at is None else pd.Timestamp(closed_at)
    prev=stamp-pd.Timedelta(minutes=minutes)
    if stamp not in f.index or prev not in f.index:return out
    a,b=f.loc[prev],f.loc[stamp]
    if not np.isfinite([a.oi_base,b.oi_base,a.oi_quote,b.oi_quote]).all() or a.oi_base<=0:return out
    delta=float((b.oi_base/a.oi_base-1)*100)
    price_delta=float((b.close/a.close-1)*100)
    return dict(out,status="ALIGNED",oi_base=float(b.oi_base),oi_quote=float(b.oi_quote),
                oi_delta_pct=delta,price_delta_pct=price_delta,closed_at=stamp.isoformat(),
                observation="PRICE_UP_OI_DOWN_SQUEEZE_COMPATIBLE" if price_delta>0 and delta<0 else "NO_PRICE_UP_OI_DOWN",
                caveat="Period end is not publication time; OI quantity change is contextual only (quote notional is mark-price dependent). Cannot prove fake volume or liquidation.")
