"""Read-only descriptive statistics on validated closed bars."""
import numpy as np
import pandas as pd


def describe(f, d):
    c = f.close
    v, a = d["v_t"], d["a_t"]
    velocity = c.ewm(span=5, adjust=False).mean().diff(3)/3
    speed = velocity.abs().iloc[-97:-1]
    rank = float((speed < abs(v)).mean()*100)
    direction = "Tăng" if v > 0 else "Giảm" if v < 0 else "Đi ngang"
    pace = "nhanh dần" if v*a > 0 else "chậm dần" if v*a < 0 else "đều"
    factors = {"Drift H1": d["mu_1h"]/(.35*d["sigma_1h"]),
               "Vận tốc M15": v/d["sigma_m15"],
               "Vị trí so với mở phiên": (d["price"]-d["day_open"])/d["sigma_1h"]}
    factors = {k: round(float(np.clip(x,-1,1))*100,1) for k,x in factors.items()}
    score = round(sum(factors.values())/len(factors),1)
    bias = "Thiên tăng" if score >= 20 else "Thiên giảm" if score <= -20 else "Trung tính"
    h = f.loc[f.index > f.index[-1]-pd.Timedelta(days=10)]
    days = (f.index[-1]-f.index[0]).total_seconds()/86400
    lo, hi = float(h.low.min()), float(h.high.max())
    pos = 100*(d["price"]-lo)/max(hi-lo,1e-12)
    edges = np.linspace(lo,hi,25)
    centers = (edges[1:]+edges[:-1])/2
    touches = ((h.low.to_numpy()[:,None] <= edges[1:]) &
               (h.high.to_numpy()[:,None] >= edges[:-1])).sum(axis=0)
    span = (f.high-f.low).replace(0,np.nan)
    body = (c-f.open)/span
    upper = (f.high-f[["open","close"]].max(axis=1))/span
    lower = (f[["open","close"]].min(axis=1)-f.low)/span
    atr = pd.concat([span.fillna(0),(f.high-c.shift()).abs(),
                     (f.low-c.shift()).abs()],axis=1).max(axis=1).rolling(14).mean()
    bottom = f.low.rolling(96).min()
    width = f.high.rolling(96).max()-bottom
    bars = pd.DataFrame(dict(x=100*(c-bottom)/width.replace(0,np.nan),
        y=body, z=span.fillna(0)/atr.replace(0,np.nan), close=c,
        body=100*body.abs(), upper=100*upper, lower=100*lower)).tail(24)
    bars["time"] = bars.index.tz_convert("Asia/Ho_Chi_Minh").strftime("%d/%m %H:%M")
    returns = np.log(c).diff().where(f.index.to_series().diff().eq(pd.Timedelta(minutes=15)))
    rv = {}
    for hours in (6,24,72):
        window = returns.tail(hours*4)
        rv[str(hours)] = float(np.sqrt(window.pow(2).sum())*100) if window.notna().all() else None
    return dict(bias=bias, score=score, factors=factors, rhythm=direction+" · "+pace,
                speed_pct=round(rank,1), low=lo, high=hi, pos=pos, days=min(days,10),
                bins=centers.tolist(), density=(touches/touches.max()).tolist(),
                tpo=float(centers[touches.argmax()]), rv=rv,
                bars=bars.astype(object).where(bars.notna(),None).to_dict("records"))
