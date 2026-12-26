"""Public Bybit linear trade candles and OI. No credentials, trading, or fallback."""
from datetime import timezone
import json
import math
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
import numpy as np
import pandas as pd

SOURCE = "Bybit BTCUSDT linear perpetual · trade candles"
INSTRUMENT = "BYBIT:BTCUSDT.P"
INTERVAL_MS = 900_000

class BybitFeedError(ValueError):
    pass

def _get(endpoint, params):
    # Do not retry a forbidden access or route through another venue/region.
    try:
        with urlopen(Request("https://api.bybit.com/v5/market/" + endpoint + "?" + urlencode(params),
                             headers={"Accept":"application/json"}), timeout=10) as res:
            doc=json.load(res)
    except HTTPError as exc:
        raise BybitFeedError(f"HTTP {exc.code}") from None
    except (URLError, TimeoutError, ValueError, OSError):
        raise BybitFeedError("TRANSPORT_OR_JSON") from None
    if not isinstance(doc,dict) or doc.get("retCode") != 0:
        raise BybitFeedError("API_REJECTED")
    result=doc.get("result")
    if not isinstance(result,dict) or result.get("category")!="linear" or (endpoint!="tickers" and result.get("symbol")!="BTCUSDT"):
        raise BybitFeedError("INSTRUMENT_MISMATCH")
    try: server=int(doc["time"])
    except (KeyError,TypeError,ValueError): raise BybitFeedError("NO_SERVER_TIME") from None
    if not isinstance(result.get("list"),list):raise BybitFeedError("NO_ROWS")
    return result, server

def get_ticker(t):
    """Latest trade price for display only; timestamp is API response time, not a fill."""
    clock=pd.Timestamp(t)
    if clock.tzinfo is None:raise BybitFeedError("TIMEZONE_REQUIRED")
    result,server=_get("tickers",dict(category="linear",symbol="BTCUSDT"))
    if abs(server-int(clock.timestamp()*1000))>120_000:
        raise BybitFeedError("TICKER_CLOCK_MISMATCH")
    rows=result["list"]
    if len(rows)!=1 or not isinstance(rows[0],dict) or rows[0].get("symbol")!="BTCUSDT":
        raise BybitFeedError("TICKER_INSTRUMENT_MISMATCH")
    try: price=float(rows[0]["lastPrice"])
    except (KeyError,TypeError,ValueError):raise BybitFeedError("INVALID_TICKER") from None
    if not math.isfinite(price) or price<=0:raise BybitFeedError("INVALID_TICKER")
    return {"status":"OBSERVED","source":"Bybit BTCUSDT linear perpetual","last_price":price,
            "api_time":pd.to_datetime(server,unit="ms",utc=True).isoformat(),"basis":"Last trade quote at API response; display only"}

def closed_cutoff(t):
    t=pd.Timestamp(t)
    if t.tzinfo is None:raise BybitFeedError("TIMEZONE_REQUIRED")
    return int(t.tz_convert("UTC").timestamp()*1000)-45_000

def get_bybit(t, *, wanted=2200):
    from zeus_quant_engine import validate
    if not 325<=wanted<=4000:raise ValueError("wanted outside supported range")
    cutoff=closed_cutoff(t)
    end=(cutoff//INTERVAL_MS)*INTERVAL_MS-INTERVAL_MS
    rows={}
    for _ in range(math.ceil(wanted/1000)+1):
        result,server=_get("kline",dict(category="linear",symbol="BTCUSDT",interval="15",limit=min(1000,wanted-len(rows)+1),end=end))
        if abs(server-int(pd.Timestamp(t).timestamp()*1000))>120_000:
            raise BybitFeedError("SERVER_CLOCK_MISMATCH")
        stamps=[]
        for row in result["list"]:
            if not isinstance(row,list) or len(row)!=7:raise BybitFeedError("INVALID_KLINE")
            try: start=int(row[0]);v=[float(x) for x in row[1:6]]
            except (TypeError,ValueError):raise BybitFeedError("INVALID_KLINE") from None
            if start%INTERVAL_MS or start>end:raise BybitFeedError("INVALID_START")
            stamps.append(start)
            close=start+INTERVAL_MS
            if close>min(cutoff,server-45_000):continue
            if not all(math.isfinite(x) for x in v) or v[4]<0:raise BybitFeedError("INVALID_VOLUME_OR_OHLC")
            if close in rows and rows[close]!=v:raise BybitFeedError("CONFLICTING_DUPLICATE")
            rows[close]=v
        if not stamps:break
        if len(rows)>=wanted:break
        new_end=min(stamps)-1
        if new_end>=end:raise BybitFeedError("PAGINATION_STALLED")
        end=new_end
    if len(rows)<wanted:raise BybitFeedError("INSUFFICIENT_HISTORY")
    f=pd.DataFrame.from_dict(rows,orient="index",columns=["open","high","low","close","volume"])
    f.index=pd.to_datetime(f.index,unit="ms",utc=True)
    f=validate(f).tail(wanted)
    if (np.diff(f.index.asi8)!=INTERVAL_MS*1_000_000).any():raise BybitFeedError("KLINE_GAP")
    if int(f.index[-1].timestamp()*1000)!=(cutoff//INTERVAL_MS)*INTERVAL_MS:raise BybitFeedError("STALE_KLINE")
    return f

def get_open_interest(t, last_close):
    # OI timestamps are generated observations, not candle-open timestamps.
    cutoff=min(closed_cutoff(t),int(pd.Timestamp(last_close).timestamp()*1000))
    result,server=_get("open-interest",dict(category="linear",symbol="BTCUSDT",intervalTime="15min",limit=200,endTime=cutoff))
    if abs(server-int(pd.Timestamp(t).timestamp()*1000))>120_000:
        raise BybitFeedError("OI_SERVER_CLOCK_MISMATCH")
    rows={}
    for row in result["list"]:
        try:stamp=int(row["timestamp"]); val=float(row["openInterest"])
        except (KeyError,TypeError,ValueError):raise BybitFeedError("INVALID_OI") from None
        if stamp>cutoff:continue
        if not math.isfinite(val) or val<=0:raise BybitFeedError("INVALID_OI")
        if stamp in rows and rows[stamp]!=val:raise BybitFeedError("OI_DUPLICATE")
        rows[stamp]=val
    if not rows:raise BybitFeedError("NO_OI")
    s=pd.Series(rows,dtype=float,name="oi_btc")
    s.index=pd.to_datetime(s.index,unit="ms",utc=True)
    s=s.sort_index()
    s.attrs["retrieved_at"]=pd.Timestamp.now(tz="UTC").isoformat()
    return s

def merge_oi(f, oi):
    """Only backwards, age <= 15m; no fill from future or another venue."""
    if oi is None or oi.empty:return f.assign(oi_btc=np.nan,oi_timestamp=pd.NaT)
    left=f.reset_index(names="timestamp")
    right=oi.rename("oi_btc").rename_axis("oi_timestamp").reset_index()
    return pd.merge_asof(left.sort_values("timestamp"),right.sort_values("oi_timestamp"),
                         left_on="timestamp",right_on="oi_timestamp",direction="backward",
                         tolerance=pd.Timedelta(minutes=15)).set_index("timestamp")

def oi_context(f,oi):
    m=merge_oi(f,oi)
    if len(m)<2 or m["oi_btc"].iloc[-2:].isna().any() or m["oi_timestamp"].iloc[-1]==m["oi_timestamp"].iloc[-2]:
        return {"status":"OI_UNAVAILABLE_OR_STALE","source":"Bybit","unit":"BTC","delta_pct":None}
    a,b=m.iloc[-2],m.iloc[-1]
    change=100*(b.oi_btc/a.oi_btc-1)
    price=100*(b.close/a.close-1)
    elapsed=(b.oi_timestamp-a.oi_timestamp).total_seconds()/60
    # Observation time is not publication first-seen time. Avoid interpreting mismatched time spans.
    aligned=(a.oi_timestamp==m.index[-2] and b.oi_timestamp==m.index[-1])
    direction="PRICE_UP_OI_DOWN · possible covering/closures" if aligned and price>0 and change<0 else "CONTEXT_ONLY"
    return {"status":"OI_OBSERVED","source":"Bybit","unit":"BTC","value":float(b.oi_btc),
            "as_of":b.oi_timestamp.isoformat(),"previous_as_of":a.oi_timestamp.isoformat(),
            "delta_pct":round(float(change),3),"oi_elapsed_minutes":elapsed,"price_delta_pct":round(float(price),3),
            "price_oi_aligned":bool(aligned),"retrieved_at":oi.attrs.get("retrieved_at"),
            "availability":"Historical observation timestamp; publication first-seen time unverified", "interpretation":direction}
