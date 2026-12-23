"""Display-only market motion from closed observations and the engine's own MC."""
import numpy as np
import pandas as pd

def capture(out, hours, prices, terminal):
    q=np.quantile(prices,[.1,.5,.9])
    out.setdefault('fan',[]).append(dict(hours=float(hours),q10=float(q[0]),q50=float(q[1]),q90=float(q[2])))
    if terminal:
        # Bounded plot domain. Keep tail mass separately, never clip the samples into edge bins.
        lo,hi=np.quantile(prices,[.002,.998])
        if hi>lo:
            counts,edges=np.histogram(prices,bins=64,range=(lo,hi))
            out['density']=dict(edges=edges.tolist(),mass=(counts/len(prices)).tolist(),
                                outside=float(1-counts.sum()/len(prices)))
        out['paths']=len(prices)

def motion(f):
    c=f.close
    delta=c.diff()
    sd=c.rolling(20).std()
    z=(c-c.rolling(20).mean())/sd.where(sd>0)
    slope={}
    for n in (8,16,64):
        t=np.arange(n)-(n-1)/2
        slope[n]=c.rolling(n).apply(lambda y:float(t@y/(t@t)),raw=True)
    scale=delta.rolling(64).std()
    er=abs(c.diff(10))/delta.abs().rolling(10).sum().replace(0,np.nan)
    x=np.column_stack([slope[16]/scale.where(scale>0),slope[64]/scale.where(scale>0),z,er])
    # Product RY pure states. Angle encoding only, no device, no forecast.
    angle=np.arctan(x)
    k=np.full(len(c),np.nan)
    k[1:]=np.prod(np.cos(np.diff(angle,axis=0)/2)**2,axis=1)
    clean=f.index.to_series().diff().eq(pd.Timedelta(minutes=15)).rolling(65).sum().eq(65)
    k[~clean.to_numpy()]=np.nan
    def val(v):return round(float(v),8) if np.isfinite(v) else None
    bars=[]
    for i in range(max(0,len(f)-192),len(f)):
        r=f.iloc[i]
        bars.append(dict(t=f.index[i].isoformat(),o=float(r.open),h=float(r.high),l=float(r.low),c=float(r.close),
                         z=val(z.iloc[i]),k=val(k[i]),**{'b'+str(n):val(v.iloc[i]) for n,v in slope.items()}))
    return dict(bars=bars,interval_minutes=15,kernel="RY_PRODUCT_FIDELITY_LAG1",slope_units="price / observed M15 bar")
