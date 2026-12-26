"""Closed-bar, causal early-reversal research. NOT a trading strategy or fake-volume detector."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd

def m30(f):
    f=f.copy()
    if "volume" not in f: f["volume"]=np.nan
    groups=f.resample("30min",closed="right",label="right")
    out=groups.agg(dict(open="first",high="max",low="min",close="last"))
    good_vol=f["volume"].where(np.isfinite(f["volume"])&(f["volume"]>0))
    out["volume"]=good_vol.resample("30min",closed="right",label="right").sum(min_count=2)
    ok=groups.size()==2
    return out.loc[ok].dropna(subset=["open","high","low","close"])

def compute_reversal(f, tf="M15", *, ttl=18):
    """Evaluate sequentially. All labels appear at closed-bar time, never at historical peak time."""
    if len(f)<35 or "volume" not in f:return {"status":"NO_VOLUME_OR_WARMUP","tf":tf,"events":[],"veto_long":False}
    f=f.sort_index()
    if f.index.has_duplicates or f.index.tz is None:raise ValueError("Invalid closed-bar timeline")
    c,o,h,l,v=[f[k].astype(float) for k in ("close","open","high","low","volume")]
    rng=(h-l).clip(lower=1e-9);body=(c-o).abs();wick=h-pd.concat([o,c],axis=1).max(axis=1)
    # Warmup and previous-candle denominator. Missing or zero volume never becomes evidence.
    validv=v.where(np.isfinite(v)&(v>0))
    ref=validv.shift().rolling(20,min_periods=20).mean()
    rvol=validv/ref
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    atr=tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean().shift()
    d=c.diff();u=d.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    down=(-d.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    rsi=(100-100/(1+u/down.replace(0,np.nan))).where(down>0,100).where(u+down>0,50)
    rsima=rsi.rolling(7,min_periods=7).mean();rsilow=rsi.shift().rolling(5,min_periods=5).min()
    prev10=h.shift().rolling(10,min_periods=10).max();prev4=l.shift().rolling(4,min_periods=4).min()
    # A 2-right-bar confirmed pivot; available only at i >= pivot+2.
    last_swing=None; swing_used=None; spike=None; watch=None; post=None; last_bull=None; events=[]
    def event(i,kind,**kw):
        events.append(dict(tf=tf,kind=kind,closed_at=f.index[i].isoformat(),**kw))
    for i in range(20,len(f)):
        expected=pd.Timedelta(minutes=15 if tf=="M15" else 30)
        if f.index[i]-f.index[i-1]!=expected:
            if watch: event(i,"DATA_GAP",watch_closed_at=watch["closed_at"])
            watch=post=spike=last_swing=last_bull=None
            continue
        if not np.isfinite([atr.iloc[i],rsi.iloc[i],rvol.iloc[i],c.iloc[i],h.iloc[i],l.iloc[i]]).all() or atr.iloc[i]<=0:
            if watch:event(i,"DATA_GAP",watch_closed_at=watch["closed_at"])
            watch=post=spike=None
            continue
        if i>=24 and l.iloc[i-2]<min(l.iloc[i-4],l.iloc[i-3],l.iloc[i-1],l.iloc[i]):
            last_swing=(i-2,float(l.iloc[i-2]))
        p=float(c.iloc[i]); hi=float(h.iloc[i]);lo=float(l.iloc[i]);op=float(o.iloc[i]);a=float(atr.iloc[i]);rv=float(rvol.iloc[i]);r=float(rsi.iloc[i])
        b=float(body.iloc[i]);rr=float(rng.iloc[i])
        bear=p<op
        sell=bool(bear and (rv>=1.25 or (np.isfinite(validv.iloc[i-1]) and v.iloc[i]>=1.3*v.iloc[i-1])) and (p-lo)/rr<.5)
        msb=bool(last_swing and last_swing[0]!=swing_used and p<last_swing[1] and c.iloc[i-1]>=last_swing[1] and bear and b>=.8*a and b/rr>=.55)
        if msb:swing_used=last_swing[0]
        climax=hi>=prev10.iloc[i] and rv>=2.2 and (wick.iloc[i]/rr>=.32 or b/rr<=.55)
        if climax or (rv>=2.2 and p>op and p>c.iloc[i-1]):
            spike=dict(i=i,volume=float(v.iloc[i]),rvol=rv,base=op)
        if watch:
            aged=i-watch["i"]>ttl
            invalid=p>watch["top"]+.15*watch["atr"]
            if aged or invalid:
                event(i,"EXPIRED" if aged else "INVALID",watch_closed_at=watch["closed_at"])
                watch=None
            else:
                near=hi>=watch["bottom"] and hi<=watch["top"]+.15*watch["atr"] and p<watch["top"]
                near_prev=h.iloc[i-1]>=watch["bottom"] and h.iloc[i-1]<=watch["top"]+.15*watch["atr"]
                decay=float(v.iloc[i])/watch["volume"]
                weak=near and r<=watch["rsi"]-3.5
                rsi_fail=r<rsima.iloc[i] and r<rsilow.iloc[i]
                evening=c.iloc[i-2]>o.iloc[i-2] and body.iloc[i-2]/rng.iloc[i-2]>=.45 and body.iloc[i-1]/rng.iloc[i-1]<=.4 and h.iloc[i-1]>=h.iloc[i-2]-.2*a and bear and p<(o.iloc[i-2]+c.iloc[i-2])/2
                cisd=bool(last_bull and last_bull[0]>=watch["i"]-3 and i-last_bull[0]<=8 and bear and p<last_bull[1]<=c.iloc[i-1])
                fail=bear and p<min(watch["bottom"],prev4.iloc[i]) and b>=.8*a and b/rr>=.55
                if msb:watch["msb_seen"]=True
                ctx=dict(watch_closed_at=watch["closed_at"],rvol=round(rv,3),vdr=round(decay,3),rsi=round(r,2),top=watch["top"],bottom=watch["bottom"])
                if fail:
                    event(i,"PUMP_FAIL",**ctx)
                    post=dict(i=i,top=watch["top"],msb=i if msb and sell else None,done=False,watch=watch["closed_at"])
                    watch=spike=None
                elif not watch["armed"] and not watch["msb_seen"] and (near or near_prev) and ((evening and near_prev) or cisd) and (weak or rsi_fail) and sell:
                    watch["armed"]=True;event(i,"ARMED_SELL_WATCH",pattern="EVENING_STAR" if evening else "CISD",**ctx)
                elif not watch["exhaust"] and not watch["armed"] and near and weak and (decay<=.75 or rv<=.8):
                    watch["exhaust"]=True; event(i,"EXHAUSTION",**ctx)
        elif spike and i-spike["i"]<=ttl:
            # Rolling local peak and lagged overextension; retrospective peak used as zone only.
            start=max(0,i-3); peak_i=start+int(np.argmax(h.iloc[start:i+1].to_numpy()))
            peak=float(h.iloc[peak_i]); peak_ref=float(h.iloc[max(0,i-16):i].max())
            reject=(wick.iloc[i]/rr>=.32 and (p-lo)/rr<=.65) or (bear and p<(o.iloc[i-1]+c.iloc[i-1])/2 and (c.iloc[i-1]>o.iloc[i-1] or h.iloc[i-1]>=prev10.iloc[i]-.25*a)) or (b/rr<=.45 and p<=c.iloc[i-1] and r<rsi.iloc[i-1])
            if climax or (peak>=peak_ref-.30*a and hi>=peak-.65*a and (peak-spike["base"]>=.8*a or peak-float(l.iloc[i-5:i+1].min())>=a) and reject):
                watch=dict(i=i,closed_at=f.index[i].isoformat(),top=peak,bottom=peak-.5*a,atr=a,
                           rsi=float(rsi.iloc[peak_i]),volume=spike["volume"],spike_rvol=spike["rvol"],exhaust=False,armed=False,msb_seen=False)
                event(i,"PUMP_WATCH",top=watch["top"],bottom=watch["bottom"],rvol=round(spike["rvol"],3),rsi=round(watch["rsi"],2))
        if post:
            if i-post["i"]>ttl or p>post["top"]:post=None
            elif not post["done"]:
                if post["msb"] is not None and i==post["msb"]+1 and c.iloc[i-1]<o.iloc[i-1] and l.iloc[i-2]-hi>=.12*atr.iloc[i-1]:
                    event(i,"MSS_FVG_CONFIRMED",watch_closed_at=post["watch"],fvg_low=hi,fvg_high=float(l.iloc[i-2]));post["done"]=True
                elif msb and sell:post["msb"]=i
        if p>op:last_bull=(i,op)
    # Keep recent lifecycle evidence, including invalidated watches; no new broker entries.
    status="ARMED_SELL_WATCH" if watch and watch["armed"] else "EXHAUSTION" if watch and watch["exhaust"] else "PUMP_WATCH" if watch else "MSS_FVG_CONFIRMED" if post and post["done"] else "PUMP_FAIL" if post else "WAIT"
    ready=bool(np.isfinite(rvol.iloc[-1]) and np.isfinite(atr.iloc[-1]) and validv.iloc[-1]>0)
    return dict(tf=tf,status=status if ready else "NO_VOLUME_OR_WARMUP",events=events[-24:],
                veto_long=bool(ready and watch),watch=watch if ready else None,
                latest_closed_at=f.index[-1].isoformat(),volume_basis="observed OHLCV; not aggressor delta or proof of fake volume")

def early_context(f):
    res={"version":"6.1","M15":compute_reversal(f,"M15")}
    res["M30"]=compute_reversal(m30(f),"M30") if "volume" in f else {"status":"NO_VOLUME_OR_WARMUP","events":[],"veto_long":False}
    return res
