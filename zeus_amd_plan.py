"""Causal AMD session plan and observed completed research-day ranges."""
import math
import numpy as np
import pandas as pd

def daily_buckets(f, symbol):
    # Group by candle CLOSE, so a candle closing exactly at the boundary belongs to prior day.
    t=f.index-pd.Timedelta(nanoseconds=1)
    zone="UTC" if symbol=="BTCUSD" else "America/New_York"
    local=t.tz_convert(zone).tz_localize(None)
    if symbol!="BTCUSD": local=local-pd.Timedelta(hours=17)
    labels=local.date
    results=[]
    for label,g in f.groupby(labels,sort=True):
        # Only retain a fully closed observed UTC day (BTC) or a nearly full observed
        # NY research session (gold/index), not a provider-verified D1 OHLC.
        if len(g)<(96 if symbol=="BTCUSD" else 80): continue
        if len(g)>96 or not g.index.to_series().diff().dropna().eq(pd.Timedelta(minutes=15)).all(): continue
        start=(pd.Timestamp(label)+(pd.Timedelta(hours=17) if symbol!="BTCUSD" else pd.Timedelta(0))).tz_localize(zone)
        end=start+pd.DateOffset(days=1)
        if g.index[-1]==f.index[-1] and g.index[-1]!=end: continue
        if g.index[0]<start or g.index[-1]>end: continue
        if symbol=="BTCUSD" and (g.index[0]!=start+pd.Timedelta(minutes=15) or g.index[-1]!=end): continue
        if symbol!="BTCUSD" and (g.index[0]>start+pd.Timedelta(hours=2,minutes=15) or g.index[-1]<end-pd.Timedelta(hours=2)): continue
        results.append({"date":str(label),"high":float(g.high.max()),"low":float(g.low.min()),"open":float(g.open.iloc[0]),"close":float(g.close.iloc[-1])})
    return results

def build_amd_plan(f,d,symbol):
    prior=daily_buckets(f,symbol)
    days=prior[-10:]
    hi=max(x["high"] for x in days) if len(days)==10 else None
    lo=min(x["low"] for x in days) if len(days)==10 else None
    p=d["price"]; sig=d["sigma_m15"]
    pos=(p-lo)/(hi-lo)*100 if hi is not None and hi>lo else None
    zone=("UNAVAILABLE" if pos is None else "PREMIUM" if pos>=70.5 else "DISCOUNT" if pos<=29.5 else "EQ_CHOP" if 45<=pos<=55 else "MID_TRANSITION")
    aH=d.get("asia_high");aL=d.get("asia_low")
    complete=d.get("asia_complete") is True
    # True daily open from active research session, not rolling 24h.
    eq=(aH+aL)/2 if aH is not None and aL is not None else None
    tr=pd.concat([f.high-f.low,(f.high-f.close.shift()).abs(),(f.low-f.close.shift()).abs()],axis=1).max(axis=1)
    atr=float(tr.tail(14).mean())
    pad=max(.65*atr,.5*sig)
    prev=prior[-1] if prior else {}
    # A reference price, never a confirmed reversal trigger. Gamma requires matching validated source.
    fv=.55*float(f.close.ewm(span=20,adjust=False).mean().iloc[-1])+.45*float(f.close.ewm(span=50,adjust=False).mean().iloc[-1])
    compatible=(d.get("gamma_wall_guard")=="CLEAR" and d.get("gamma_flip") is not None and d.get("gamma_stale") is False)
    pivot=d["gamma_flip"] if compatible else .5*d["day_open"]+.5*fv
    bias="BULLISH_CONTEXT" if p>pivot and d["mu_1h"]>0 else "BEARISH_CONTEXT" if p<pivot and d["mu_1h"]<0 else "NEUTRAL_CONTEXT"
    vn=f.index[-1].tz_convert("Asia/Ho_Chi_Minh");shift=int(4<=vn.month<=10)
    hours=vn.hour+vn.minute/60
    phase="A" if 6-shift<=hours<14-shift else "M" if 14-shift<=hours<16-shift else "D" if 16-shift<=hours<24-shift else "OFF_SESSION"
    return {"amd_phase":phase,"phase_basis":"VN clock, not proof of market manipulation",
        "bias":bias,"htf_high":hi,"htf_low":lo,"htf_pos_pct":pos,"htf_zone":zone,
        "htf_days_available":len(days),"htf_basis":"10 completed observed research-day buckets; not broker D1",
        "in_eq_chop":zone=="EQ_CHOP","daily_open":d["day_open"],"pdh":prev.get("high"),"pdl":prev.get("low"),"prior_research_day":prev.get("date"),
        "asia_high":aH,"asia_low":aL,"asia_eq":eq,"asia_complete":complete,
        "bsl_trap":[aH,aH+pad] if complete and aH is not None else None,
        "ssl_trap":[aL-pad,aL] if complete and aL is not None else None,
        "swept_bsl":d.get("swept_bsl",False),"swept_ssl":d.get("swept_ssl",False),
        "reversal_pivot":pivot,"reversal_source":"matched Gamma reference" if compatible else "0.5*research daily open + 0.5*EMA fair-value proxy",
        "reversal_confirmed_level":d.get("reversal_level"),
        "no_chase_high":prev["high"]-sig if prev else None,"no_chase_low":prev["low"]+sig if prev else None,
        "plan_summary":"Context only. Wait for confirmed sweep/reclaim and validated execution evidence."}
