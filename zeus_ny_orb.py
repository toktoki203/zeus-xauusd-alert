"""NY_ORB_V2_COST15_HOLIDAY, research-only Twelve Data XAU/USD.

Archived reference SHA256 085bb5942efe100b671743832296d4165444c1923ec06af40051b1ec2b7ad1b2.
Fixed UTC opening timestamps 13/14 -> closes at 21/22 VN, as tested.
NY local DST is used by the independent market-open gate, not to shift these
backtested slots. H1 entry is next open +/- half estimated spread. Live
observation waits for the first M15 bar to close; it is not executable advice.
V2 has no early-BE. Added live cost<=15% and holiday veto. No broker fill.
"""
from datetime import timedelta
import math
import pandas as pd
from zeus_market_policy import source_basis, research_bar_allowed

VERSION="NY_ORB_V2_COST15_HOLIDAY"
SPREAD=0.28  # estimated historical price-unit cost, not current broker quote
BASIS=source_basis("XAUUSD")
STATE="ny_orb_state.json"

def eligible_open(stamp):
    x=pd.Timestamp(stamp).tz_convert("UTC")
    return (x.hour in (13,14) and x.minute==0 and x.weekday()<5
            and x.weekday()!=2 and not (x.month==12 and x.day>=20 or x.month==1 and x.day<=3))

def signal_slot(t):
    t=pd.Timestamp(t).tz_convert("UTC")
    candidate=t.floor("h")-pd.Timedelta(hours=1)
    return candidate if eligible_open(candidate) else None

def add_features(f):
    """H1 open-labelled UTC index; exact feature equations from archived reference."""
    d=f.copy()
    prev=d.close.shift(1)
    tr=pd.concat([d.high-d.low,(d.high-prev).abs(),(d.low-prev).abs()],axis=1).max(axis=1)
    d["atr14"]=tr.rolling(14).mean()
    for n in (21,50):
        d[f"ema{n}"]=d.close.ewm(span=n,adjust=False).mean()
    d["day"]=d.index.floor("D")
    daily=d.groupby("day").close.last()
    for n in (21,50):
        d[f"d_ema{n}"]=d.day.map(daily.ewm(span=n,adjust=False).mean().shift(1))
    d["prior_days"]=d.day.map(pd.Series(range(len(daily)),index=daily.index))
    d["or_high"]=d.high.shift(1).rolling(3).max()
    d["or_low"]=d.low.shift(1).rolling(3).min()
    d["or_mid"]=(d.or_high+d.or_low)/2
    return d

def warmup_ok(h1,slot):
    """At least 50 actual completed prior-day groups with no required hour
    missing in those 50 groups; ignore known research closures."""
    day=slot.floor("D")
    prior=h1.loc[h1.index<day]
    days=prior.index.floor("D").unique()
    if len(days)<50:return False
    # Check all expected H1 hours from oldest of 50 prior groups up to day.
    for h in pd.date_range(days[-50],day-pd.Timedelta(hours=1),freq="h"):
        required=all(research_bar_allowed("XAUUSD",(h.to_pydatetime()+timedelta(minutes=m))) for m in (15,30,45,60))
        if required and h not in prior.index:return False
    return True

def candidate(features,stamp,*,min_days=50):
    """Candidate uses only signal close and previous bars; no entry price yet."""
    if stamp not in features.index or not eligible_open(stamp):
        return None
    idx=features.index.get_loc(stamp)
    if idx<60 or not isinstance(idx,int) and not hasattr(idx,"__index__"):
        return None
    row=features.loc[stamp]
    if row.prior_days<min_days or not all(math.isfinite(row[k]) for k in ("atr14","or_mid","or_high","or_low","ema21","ema50","d_ema21","d_ema50")) or row.atr14<=0:
        return None
    # OR must really be the 3 immediately preceding H1 bars.
    if list(features.index[idx-3:idx])!=list(pd.date_range(stamp-pd.Timedelta(hours=3),periods=3,freq="h")):
        return None
    side="BUY" if row.d_ema21>row.d_ema50 and row.ema21>row.ema50 and row.close>row.or_high else "SELL" if row.d_ema21<row.d_ema50 and row.ema21<row.ema50 and row.close<row.or_low else None
    if side is None: return None
    sign=1 if side=="BUY" else -1
    return dict(id=f"{VERSION}:{stamp.isoformat()}:{side}",model=VERSION,source_basis=BASIS,
                side=side,signal_dt=stamp.isoformat(),entry_dt=(stamp+pd.Timedelta(hours=1)).isoformat(),
                sl=float(row.or_mid-sign*0.15*row.atr14),state="PENDING")

def enter(ticket,raw_entry,*,cost_limit=.15):
    out=ticket.copy(); sign=1 if out["side"]=="BUY" else -1
    entry=float(raw_entry)+sign*.5*SPREAD
    risk=sign*(entry-out["sl"])
    if not math.isfinite(risk) or risk<=2*SPREAD or SPREAD/risk>cost_limit:
        return None
    out.update(state="ACTIVE",entry=entry,risk=risk,cost_ratio=SPREAD/risk,
               tp1=entry+sign*risk,tp2=entry+sign*2.5*risk,be=entry+sign*.05*risk,
               cur_sl=out["sl"],tp1_hit=False,hold_bars=0,last_h1=None)
    return out

def advance(ticket,bar,stamp):
    """One closed H1 bar; SL checked first exactly as V2. TP1 activates BE
    for subsequent bars (same-bar TP2 is allowed by the reference)."""
    s=ticket; sign=1 if s["side"]=="BUY" else -1
    adverse=bar.low if sign==1 else bar.high
    favorable=bar.high if sign==1 else bar.low
    s["last_h1"]=stamp.isoformat(); s["hold_bars"]+=1
    hit=lambda px: sign*(favorable-px)>=0
    events=[]
    if sign*(adverse-s["cur_sl"])<=0:
        reason="TP1_BE" if s["tp1_hit"] else "SL"
        pnl=.60+.40*.05 if s["tp1_hit"] else -1.
    else:
        if not s["tp1_hit"] and hit(s["tp1"]):
            s.update(tp1_hit=True,cur_sl=s["be"])
            events.append("TP1")
        if s["tp1_hit"] and hit(s["tp2"]):
            reason="TP2"; pnl=.60+.40*2.5
        elif s["hold_bars"]>=24:
            rem=sign*(bar.close-s["entry"])/s["risk"]
            reason="TP1_TIME" if s["tp1_hit"] else "TIME"
            pnl=.60+.40*rem if s["tp1_hit"] else rem
        else:
            return events
    s.update(state="CLOSED",exit_reason=reason,pnl_r=float(pnl-s["cost_ratio"]),
             exit_dt=stamp.isoformat())
    return events+[reason]

def active(state):
    return isinstance(state.get("ticket"),dict) and state["ticket"].get("state") in ("PENDING","ACTIVE")

def process(state,f,t,fetch_h1,*,allow_new=True):
    """Pure-ish state machine consuming validated close-labelled M15.
    fetch_h1 callback is invoked once per eligible slot, metered by engine.
    Returns updated state + status + events; no network or file writes here."""
    import copy
    from zeus_quant_engine import aggregate
    s=copy.deepcopy(state); events=[]; t=pd.Timestamp(t).tz_convert("UTC")
    def emit(kind,stamp,ticket):
        events.append({"event_id":f"{ticket['id']}:{kind}","kind":kind,
                       "closed_at":stamp.isoformat(),"ticket":copy.deepcopy(ticket)})
    # Existing model is always managed even when a fresh setup is not permitted.
    was_active=active(s)
    slot=signal_slot(t)
    last=s.get("ticket") or {}
    prior_exit=last.get("exit_dt")
    same_bar_exit=slot is not None and prior_exit is not None and slot<=pd.Timestamp(prior_exit)
    if not was_active and not same_bar_exit and allow_new and slot is not None and s.get("last_signal")!=slot.isoformat():
        # Only current slot and fresh data, never historical catch-up setup.
        if f.index[-1]>=slot+pd.Timedelta(hours=1):
            s["last_signal"]=slot.isoformat()  # reserve one request per slot
            try:
                hist=fetch_h1()
                feat=add_features(hist)
                if slot not in feat.index or not warmup_ok(hist,slot):
                    return s,"WAIT_H1_WARMUP_OR_FRESHNESS",[]
                # Same-source OHLC should match four constituent closed M15 bars.
                local=aggregate(f.loc[f.index<=slot+pd.Timedelta(hours=1)],1)
                end=slot+pd.Timedelta(hours=1)
                if end not in local.index or not all(math.isclose(float(hist.loc[slot,k]),float(local.loc[end,k]),rel_tol=0,abs_tol=.005) for k in ("open","high","low","close")):
                    return s,"WAIT_H1_M15_SOURCE_MISMATCH",[]
            except Exception:
                return s,"WAIT_H1_UNAVAILABLE",[]
            c=candidate(feat,slot)
            if c:s["ticket"]=c
    ticket=s.get("ticket")
    if active(s) and ticket["state"]=="PENDING":
        first=pd.Timestamp(ticket["entry_dt"])+pd.Timedelta(minutes=15)
        if first in f.index:
            fresh=0<= (t-first).total_seconds()<=55*60
            if not fresh:
                ticket.update(state="CANCELLED",exit_reason="ENTRY_OBSERVATION_STALE")
                return s,"WAIT_ENTRY_STALE",events
            trade=enter(ticket,f.loc[first,"open"])
            if trade is None:
                ticket.update(state="CANCELLED",exit_reason="COST_GATE")
                return s,"WAIT_COST_GATE",events
            s["ticket"]=ticket=trade
            emit("NEW_SETUP",first,ticket)
        elif f.index[-1]>=first:
            # First entry bar missing, do not substitute a later price.
            ticket.update(state="CANCELLED",exit_reason="ENTRY_BAR_MISSING")
            return s,"WAIT_ENTRY_BAR_MISSING",events
    if active(s) and ticket["state"]=="ACTIVE":
        bars=aggregate(f,1)
        bars.index=bars.index-pd.Timedelta(hours=1)
        entry=pd.Timestamp(ticket["entry_dt"])
        start=pd.Timestamp(ticket["last_h1"])+pd.Timedelta(hours=1) if ticket["last_h1"] else entry
        for stamp,bar in bars.loc[bars.index>=start].iterrows():
            # Only scheduled gaps may be skipped. No inferred outcomes when
            # a required H1 interval was missing or partially observed.
            while start<stamp:
                if any(research_bar_allowed("XAUUSD",(start.to_pydatetime()+timedelta(minutes=m))) for m in (15,30,45,60)):
                    return s,"WAIT_H1_GAP",events
                start+=pd.Timedelta(hours=1)
            for kind in advance(ticket,bar,stamp):
                emit(kind,stamp+pd.Timedelta(hours=1),ticket)
            start=stamp+pd.Timedelta(hours=1)
            if not active(s):break
    return s, ("ACTIVE" if active(s) else "WAIT"),events

def state_valid(s):
    if not isinstance(s,dict) or s.get("version")!=VERSION:return False
    ticket=s.get("ticket")
    try:
        if s.get("last_signal") is not None and not eligible_open(pd.Timestamp(s["last_signal"])):return False
    except (ValueError,TypeError):return False
    if ticket is None:return True
    if not isinstance(ticket,dict) or ticket.get("model")!=VERSION or ticket.get("source_basis")!=BASIS:
        return False
    try:
        assert ticket["side"] in ("BUY","SELL")
        assert ticket["state"] in ("PENDING","ACTIVE","CLOSED","CANCELLED")
        signal=pd.Timestamp(ticket["signal_dt"]); entry_dt=pd.Timestamp(ticket["entry_dt"])
        assert signal.tzinfo is not None and entry_dt.tzinfo is not None and eligible_open(signal)
        assert entry_dt==signal+pd.Timedelta(hours=1)
        assert ticket["id"]==f"{VERSION}:{signal.isoformat()}:{ticket['side']}"
        assert math.isfinite(ticket["sl"]) and ticket["sl"]>0
        if ticket["state"]=="ACTIVE":
            assert ticket["hold_bars"] in range(24)
            assert all(math.isfinite(ticket[k]) for k in ("entry","risk","tp1","tp2","be","cur_sl","cost_ratio"))
            sign=1 if ticket["side"]=="BUY" else -1
            assert ticket["risk"]>2*SPREAD and 0<=ticket["cost_ratio"]<=.15
            assert math.isclose(ticket["risk"],sign*(ticket["entry"]-ticket["sl"]))
            assert math.isclose(ticket["cost_ratio"],SPREAD/ticket["risk"])
            assert math.isclose(ticket["tp1"],ticket["entry"]+sign*ticket["risk"])
            assert math.isclose(ticket["tp2"],ticket["entry"]+sign*2.5*ticket["risk"])
            assert math.isclose(ticket["be"],ticket["entry"]+sign*.05*ticket["risk"])
            assert isinstance(ticket["tp1_hit"],bool)
            assert math.isclose(ticket["cur_sl"],ticket["be"] if ticket["tp1_hit"] else ticket["sl"])
            if ticket["hold_bars"]==0: assert ticket["last_h1"] is None
            else:
                last_h1=pd.Timestamp(ticket["last_h1"])
                assert last_h1.tzinfo is not None and last_h1>=entry_dt
        return True
    except (AssertionError,KeyError,TypeError,ValueError,OverflowError):
        return False
