"""Read-only morphology and structural diagnostics from closed M15 bars."""
import numpy as np
import pandas as pd
STEP=pd.Timedelta(minutes=15)

def _finite(x):
    return float(x) if np.isfinite(x) else None

def realized_volatility(f):
    r=np.log(f.close).diff().where(f.index.to_series().diff().eq(STEP))
    end=f.index[-1];term={}
    for hours in (6,24,72):
        start=end-pd.Timedelta(hours=hours)
        x=r.loc[r.index>start].dropna().to_numpy();n=hours*4
        term[str(hours)]=dict(observations=len(x),expected=n,coverage=len(x)/n,
            rv_pct=float(100*np.sqrt(np.dot(x,x))) if f.index[0]<=start and len(x)>=.75*n else None)
    for row in term.values():
        row["sigma_per_sqrt_hour_pct"]=row["rv_pct"]/np.sqrt(row["observations"]/4) if row["rv_pct"] is not None else None
    short=term["6"]["sigma_per_sqrt_hour_pct"];long=term["72"]["sigma_per_sqrt_hour_pct"]
    structure="UNAVAILABLE" if short is None or long is None or long<=0 else "SHORT_HORIZON_ELEVATED" if short>1.2*long else "SHORT_HORIZON_COMPRESSED" if short<.8*long else "SIMILAR_REALIZED_SCALE"
    x=r.loc[r.index>end-pd.Timedelta(hours=24)].dropna().to_numpy();skew=kurt=None
    if len(x)>=24 and x.std()>0:
        z=(x-x.mean())/x.std()
        skew,kurt=_finite(np.mean(z**3)),_finite(np.mean(z**4)-3)
    return dict(options_surface_status="AWAITING_OPTIONS_CHAIN",sabr_alpha=None,sabr_rho=None,sabr_nu=None,dupire_local_vol_pct=None,
        realized_source="REALIZED_OHLC_DERIVED_NOT_OPTIONS_IV",realized_units="percent; nonannualized; observed intervals only",
        rv_by_hours=term,rv_6h_pct=term["6"]["rv_pct"],rv_24h_pct=term["24"]["rv_pct"],rv_72h_pct=term["72"]["rv_pct"],realized_skew=skew,excess_kurtosis=kurt,term_structure=structure)

def structural_liquidity(f,n_bins=24):
    x=f.tail(120);h=x.high.to_numpy();l=x.low.to_numpy();low,high=float(l.min()),float(h.max())
    out=dict(source_type="STRUCTURAL_OHLC_POOL",is_l2=False,vpoc=None,tpo_poc=None,vpoc_tpo_div=None,nearest_bsl_pool=None,nearest_ssl_pool=None,bins=[])
    if high<=low:return out
    edges=np.linspace(low,high,n_bins+1);centers=(edges[:-1]+edges[1:])/2
    t=np.zeros(n_bins,dtype=int);p=t.copy();vol=np.zeros(n_bins)
    v=pd.to_numeric(x.volume,errors="coerce").to_numpy(float) if "volume" in x else None
    have_vol=bool(v is not None and np.isfinite(v).all() and (v>=0).all() and v.sum()>0)
    def b(y):return int(np.clip(np.searchsorted(edges,y,side="right")-1,0,n_bins-1))
    for i in range(len(x)):
        a,c=b(l[i]),b(h[i]);t[a:c+1]+=1
        if have_vol:vol[a:c+1]+=v[i]/(c-a+1)
    for i in range(2,len(x)-2):
        if h[i]>max(h[i-2:i].max(),h[i+1:i+3].max()):p[b(h[i])]+=1
        if l[i]<min(l[i-2:i].min(),l[i+1:i+3].min()):p[b(l[i])]+=1
    vn=vol/max(float(vol.max()),1e-12);pn=p/max(int(p.max()),1)
    score=.65*vn+.35*pn if have_vol else pn
    def pool(mask):
        valid=np.flatnonzero(mask&(score>0))
        return float(centers[valid[np.argmax(score[valid])]]) if len(valid) else None
    vp=float(centers[np.argmax(vol)]) if have_vol else None
    tp=float(centers[np.argmax(t)])
    out.update(volume_status="FEED_VOLUME_DISTRIBUTED_ACROSS_BAR_RANGE" if have_vol else "VOLUME_UNAVAILABLE",
        pool_basis="Strongest scored bin on each side; not pending orders",
        vpoc=vp,tpo_poc=tp,vpoc_tpo_div=vp-tp if vp is not None else None,
        nearest_bsl_pool=pool(centers>float(x.close.iloc[-1])),nearest_ssl_pool=pool(centers<float(x.close.iloc[-1])),
        bins=[dict(price=float(y),intensity=float(score[i]),vol_norm=float(vn[i]) if have_vol else None,tpo_count=int(t[i]),pivots=int(p[i])) for i,y in enumerate(centers)])
    return out

def candle_morphology(f,*,htf_bounds=None):
    r=f.high-f.low;base=r.shift().rolling(14,min_periods=14).mean()
    low=f.low.shift().rolling(96,min_periods=24).min();high=f.high.shift().rolling(96,min_periods=24).max()
    basis=pd.Series(False,index=f.index)
    if htf_bounds is not None:
        hl=htf_bounds.htf_low.reindex(f.index);hh=htf_bounds.htf_high.reindex(f.index)
        basis=hl.notna()&hh.notna()&(hh>hl)
        low=low.where(~basis,hl);high=high.where(~basis,hh)
    v=pd.to_numeric(f.volume,errors="coerce").where(lambda s:np.isfinite(s)&(s>=0)) if "volume" in f else pd.Series(np.nan,index=f.index)
    vb=v.shift().rolling(24,min_periods=24).mean();points=[]
    for i in range(max(0,len(f)-24),len(f)):
        o,h,l,c=map(float,f[["open","high","low","close"]].iloc[i]);span=h-l
        body=(c-o)/span if span>0 else 0.;up=(h-max(o,c))/span if span>0 else 0.;down=(min(o,c)-l)/span if span>0 else 0.
        e=None;es="INSUFFICIENT_RANGE_HISTORY"
        if np.isfinite(base.iloc[i]) and base.iloc[i]>0:
            e=span/base.iloc[i];es="OHLC_RANGE_ONLY"
            if np.isfinite(v.iloc[i]) and np.isfinite(vb.iloc[i]) and vb.iloc[i]>0:
                e*=np.sqrt(v.iloc[i]/vb.iloc[i]);es="RANGE_X_SQRT_FEED_VOLUME_RATIO"
        pos=100*(c-low.iloc[i])/(high.iloc[i]-low.iloc[i]) if high.iloc[i]>low.iloc[i] else np.nan
        label="NEUTRAL_ROTATION"
        if e is None:label="INSUFFICIENT_HISTORY"
        elif abs(body)>=.65 and e>=1.25:label="DISPLACEMENT_CANDIDATE_BULL" if body>0 else "DISPLACEMENT_CANDIDATE_BEAR"
        elif up>=.52 and e>=1:label="UPPER_WICK_PIN_CANDIDATE"
        elif down>=.52 and e>=1:label="LOWER_WICK_PIN_CANDIDATE"
        elif es=="RANGE_X_SQRT_FEED_VOLUME_RATIO" and e>=1.45 and abs(body)<=.32:label="ABSORPTION_CANDIDATE"
        elif e<=.65:label="COMPRESSION_CANDIDATE"
        points.append(dict(bar_offset=i-len(f)+1,closed_at=f.index[i].isoformat(),close=c,x_range_pct=_finite(np.clip(pos,0,100)),
            x_outside_range=bool(pos<0 or pos>100),y_kinetic=body,z_energy=_finite(e) if e is not None else None,
            energy_source=es,x_reference="PRIOR_CONFIRMED_HTF_RANGE" if basis.iloc[i] else "PRIOR_96_M15_RANGE_PROXY",body_pct=abs(body)*100,upper_wick_pct=up*100,lower_wick_pct=down*100,archetype=label))
    return dict(trajectory_24=points,current=points[-1],current_archetype=points[-1]["archetype"],
        current_summary="Morphology only; wick is not confirmed sweep; displacement is not structure break.",
        x_reference="PRIOR_CONFIRMED_HTF_RANGE" if basis.tail(24).all() else "MIXED_CAUSAL_RANGE_BASIS" if basis.tail(24).any() else "PRIOR_96_M15_RANGE_PROXY")

def build_diagnostics(f,*,htf_bounds=None):
    return dict(vol_surface=realized_volatility(f),liquidity_map=structural_liquidity(f),candle_3d=candle_morphology(f,htf_bounds=htf_bounds))
