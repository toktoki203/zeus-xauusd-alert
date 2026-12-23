import numpy as np
import pandas as pd
from zeus_session_plan import session_times,structure,historical_transitions,build_session_plan,contiguous_slice,wilson

def bars(n=40):
    ix=pd.date_range('2026-12-23T00:00Z',periods=n,freq='15min')
    return pd.DataFrame(dict(open=99.8,high=101.,low=99.,close=100.),index=ix)

def test_session_clocks_dst():
    _,a,lon,ny,_=session_times('2026-12-23')
    assert (a.hour,lon.hour,ny.hour)==(14,15,20)
    _,_,lon,ny,_=session_times('2026-03-18')
    assert (lon.hour,ny.hour)==(15,19)
    _,_,lon,ny,_=session_times('2026-07-08')
    assert (lon.hour,ny.hour)==(14,19)

def test_confirm_sweep_then_mss_no_lookahead():
    f=bars();f.iloc[20,f.columns.get_loc('high')]=102.
    f.iloc[25]=[97.,100.,94.,96.]
    f.iloc[26]=[96.,104.,95.,103.]
    a1=f.index[24]
    a=structure(f,a1,95.,105.,f.index[25])
    assert a['event']=='SSL_RECLAIM'
    b=structure(f,a1,95.,105.,f.index[26])
    assert b['event']=='MSS_BULL' and b['level']==102.
    assert structure(f.iloc[:26],a1,95.,105.,f.index[25])['event']==a['event']

def test_break_retest_and_dual():
    f=bars();f.iloc[25]=[95.,95.,93.,94.];f.iloc[26]=[94.,94.9,93.,93.5];f.iloc[27]=[93.5,95.2,92.,94.]
    assert structure(f,f.index[24],95.,105.,f.index[25])['event']=='NO_TRIGGER'
    assert structure(f,f.index[24],95.,105.,f.index[26])['event']=='BREAK_BELOW'
    assert structure(f,f.index[24],95.,105.,f.index[27])['event']=='RETEST_BELOW'
    f.iloc[25]=[100.,106.,94.,100.]
    assert structure(f,f.index[24],95.,105.,f.index[25])['event']=='DUAL_SWEEP'

def test_history_causal_and_complete():
    ix=pd.date_range('2026-12-21T00:00+07:00','2026-12-24T00:00+07:00',freq='15min').tz_convert('UTC')
    f=pd.DataFrame(dict(open=100.,high=105.,low=95.,close=100.),index=ix)
    t0=pd.Timestamp('2026-12-23T14:00+07:00')
    r=historical_transitions(f,t0);assert len(r)==2 and all(x['eu']=='INSIDE' for x in r)
    x=f.copy();x.loc[x.index>t0,'close']=9999.
    assert historical_transitions(x,t0)==r
    gap=f.drop(pd.Timestamp('2026-12-22T15:00+07:00'))
    assert len(historical_transitions(gap,t0))==1
    lo,hi=wilson(1,4);assert lo<.25<hi

def test_plan_provisional_and_guard():
    ix=pd.date_range('2026-12-22T00:00Z','2026-12-23T07:00Z',freq='15min')
    f=pd.DataFrame(dict(open=100.,high=105.,low=95.,close=100.),index=ix)
    d=dict(closed_at=ix[-1].isoformat(),price=100.,mu_1h=-.2,r_k=1.5,w2_z=.2,vr_t=1.,v43_guard='VETO_SHORT_LIMIT',amd_plan=dict(asia_low=95.,asia_high=105.,asia_complete=True,pdh=110.,pdl=90.))
    p=build_session_plan(f,d);assert p['complete'] and p['side']=='LOWER' and p['blocked'];assert p['down']==90.
    d['amd_plan']['asia_complete']=False
    assert not build_session_plan(f,d)['complete']

def test_real_entrypoint_png_and_mismatch(tmp_path,monkeypatch):
    import struct
    from zeus_amd_forward import render_forward
    import zeus_amd_forward as af
    orig=af.forecast
    monkeypatch.setattr(af,'forecast',lambda d:orig(d,n=1000,ns=500))
    ix=pd.date_range('2026-12-22T00:00Z','2026-12-23T07:00Z',freq='15min')
    f=pd.DataFrame(dict(open=100.,high=105.,low=95.,close=100.),index=ix)
    d=dict(symbol='XAUUSD',source='Twelve Data XAU/USD',data_mode='ALTERNATE',action_gate='WAIT',stale=False,
       closed_at=ix[-1].isoformat(),timestamp_vn='23/12/2026 14:00',age_minutes=4,price=100.,mu_1h=-.2,sigma_1h=2.,r_k=1.5,
       w2_z=.2,vr_t=1.,v43_guard='VETO_SHORT_LIMIT',amd_plan=dict(asia_low=95.,asia_high=105.,asia_complete=True,pdh=110.,pdl=90.,htf_zone='DISCOUNT'))
    d['motion']={'bars':[{'t':stamp.isoformat(),'c':100.} for stamp in ix[-192:]]}
    p=tmp_path/'card.png';assert render_forward(d,p,f=f)
    assert struct.unpack('>II',p.read_bytes()[16:24])==(1600,1100)
    assert not render_forward(dict(d,stale=True),p,f=f)

def test_neutral_watch_is_nearest_not_default_bearish():
    ix=pd.date_range('2026-12-22T00:00Z','2026-12-23T07:00Z',freq='15min')
    f=pd.DataFrame(dict(open=100.,high=105.,low=95.,close=103.),index=ix)
    d=dict(closed_at=ix[-1].isoformat(),price=103.,mu_1h=0.,r_k=.02,w2_z=1.3,vr_t=1.2,
           v43_guard='SQUEEZE_BULL',amd_plan=dict(asia_low=95.,asia_high=105.,asia_complete=True,pdh=110.,pdl=90.))
    p=build_session_plan(f,d);assert p['side']=='NEUTRAL' and p['watch']=='UPPER'
