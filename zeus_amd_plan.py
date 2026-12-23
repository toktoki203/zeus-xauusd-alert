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
    fv,b,prob=h1_inputs(f)
    compatible=(d.get("gamma_wall_guard")=="CLEAR" and d.get("gamma_flip") is not None and d.get("gamma_stale") is False)
    pivot=d["gamma_flip"] if compatible else (.5*d["day_open"]+.5*fv if fv is not None else None)
    bias="BULLISH_CONTEXT" if pivot is not None and p>pivot and d["mu_1h"]>0 else "BEARISH_CONTEXT" if pivot is not None and p<pivot and d["mu_1h"]<0 else "NEUTRAL_CONTEXT"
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
        "reversal_pivot":pivot,"reversal_source":"matched Gamma reference" if compatible else "0.5*research daily open + 0.5*FV_q H1",
        "reversal_confirmed_level":d.get("reversal_level"),
        "no_chase_high":prev["high"]-sig if prev else None,"no_chase_low":prev["low"]+sig if prev else None,
        **scenario(d,eq,fv,b,prob,bias,complete)}


def confluence_zone(anchors, sigma):
    mid=float(np.median(anchors))
    lo=max(min(anchors),mid-.85*sigma)
    hi=min(max(anchors),mid+.85*sigma)
    if hi-lo < .45*sigma:
        lo,hi=mid-.25*sigma,mid+.25*sigma
    return [float(lo),float(hi)]


def route(bias,prob,rk):
    if prob is None or rk is None or bias not in ("BULLISH_CONTEXT","BEARISH_CONTEXT"):
        return "NEUTRAL_WAIT"
    return "CONTINUATION_PULLBACK" if prob>.05 or rk>=1.15 else "MEAN_REVERSION_RANGE"


def h1_inputs(f):
    from scipy.stats import linregress
    from zeus_quant_engine import aggregate
    h=aggregate(f,1)
    if len(h)<50:
        return None,None,None
    c=h.close
    fv=float(.35*c.ewm(span=20,adjust=False).mean().iloc[-1]+.30*c.tail(20).mean()
             +.20*c.ewm(span=50,adjust=False).mean().iloc[-1]
             +.075*(h.high.tail(26).max()+h.low.tail(26).min()))
    x=c.tail(48).to_numpy()
    if np.std(x[:-1])<=1e-8 or np.std(np.diff(x))<=1e-10:
        return fv,None,None
    lr=linregress(x[:-1],np.diff(x))
    if not math.isfinite(lr.pvalue):return fv,None,None
    return fv,float(lr.slope),float(lr.pvalue)


def scenario(d,eq,fv,b,prob,bias,complete):
    # OLS slope p-value is a routing heuristic, not calibrated reversal odds.
    result=dict(fv_q=fv,ou_b=b,ou_p=prob,ou_mean_rev=None if prob is None else b<0 and prob<=.05,
                retest_zone=None,retest_mid=None,scenario_type="NEUTRAL_WAIT",target_d=None,
                invalidation_h1=None,plan_summary="WAIT · Thiếu neo phiên Á hoặc dữ liệu H1.")
    if eq is None or fv is None or not d.get("sigma_1h"):return result
    lo,hi=confluence_zone([d["day_open"],fv,eq],d["sigma_1h"])
    mid=(lo+hi)/2
    mode=route(bias,prob,d.get("r_k"))
    result.update(retest_zone=[lo,hi],retest_mid=mid,scenario_type=mode)
    label="OB" if complete else "OB tạm"
    stat=f"{prob:.5g}" if prob is not None else "N/A"
    summary=f"{label} {lo:,.2f}–{hi:,.2f} · OU p={stat} · "
    if mode=="NEUTRAL_WAIT":
        summary+="WAIT, chưa có hướng và mốc gãy H1."
    else:
        bull=bias=="BULLISH_CONTEXT"
        level=min(lo,d["asia_low"]) if bull else max(hi,d["asia_high"])
        result["invalidation_h1"]=level
        if mode=="CONTINUATION_PULLBACK":
            # Research objective only, never populate the execution ticket.
            target=max(d["price"],mid,d["h1_close_max30"])+2*d["sigma_1h"] if bull else min(d["price"],mid,d["h1_close_min30"])-2*d["sigma_1h"]
            result["target_d"]=target
            summary+=f"Hồi về OB, sau đó {'tăng' if bull else 'giảm'} tới D {target:,.2f}."
        else:
            summary+="Hồi biên, dừng tại OB."
        summary+=f" Gãy khi H1 đóng {'dưới' if bull else 'trên'} {level:,.2f}."
    result["plan_summary"]=summary
    return result
