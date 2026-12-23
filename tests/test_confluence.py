from datetime import datetime,timezone
import numpy as np
import pandas as pd
from zeus_amd_plan import confluence_zone,route,scenario,h1_inputs
from zeus_notify import caption,daily_amd_caption

def test_thresholds():
    for bias in ['BEARISH_CONTEXT','BULLISH_CONTEXT']:
        assert route(bias,.05,1.14999)=='MEAN_REVERSION_RANGE'
        assert route(bias,.05,1.15)=='CONTINUATION_PULLBACK'
        assert route(bias,.050001,.1)=='CONTINUATION_PULLBACK'
        assert route(bias,None,2)=='NEUTRAL_WAIT'
    assert route('NEUTRAL_CONTEXT',.5,2)=='NEUTRAL_WAIT'
    assert confluence_zone([5,5,5],2)==[4.5,5.5]
    assert np.allclose(confluence_zone([2,5,30],2),[3.3,6.7])

def test_summary_and_invalidation():
    d=dict(day_open=101,asia_high=104,asia_low=97,price=99,sigma_1h=2,r_k=1,h1_close_min30=96)
    for p in (.03,.31):
        a=scenario(d,100,101,-.2,p,'BEARISH_CONTEXT',True)
        assert a['invalidation_h1']==104
        assert a['target_d']==(None if p==.03 else 92)
        d['amd_plan']=a
        now=datetime.now(timezone.utc)
        for txt in (caption("XAUUSD",d,"London",now),daily_amd_caption(d,now)):
            assert a['plan_summary'] in txt and 'H1 đóng trên 104.00' in txt and len(txt)<=1000
    assert scenario(d,100,101,-.2,.03,'BULLISH_CONTEXT',True)['invalidation_h1']==97

def test_closed_h1_only():
    ix=pd.date_range('2026-12-19T00:15Z',periods=241,freq='15min')
    y=np.random.default_rng(12).normal(100,2,len(ix))
    f=pd.DataFrame(dict(open=y,high=y+1,low=y-1,close=y),index=ix)
    c=f.close.iloc[3::4]
    fv,b,p=h1_inputs(f)
    assert (fv,b,p)==h1_inputs(f.iloc[:-1])
    assert np.isclose(fv,.35*c.ewm(span=20,adjust=False).mean().iloc[-1]+.30*c.tail(20).mean()+.20*c.ewm(span=50,adjust=False).mean().iloc[-1]+.075*(max(y[-105:-1])+min(y[-105:-1])))
    assert h1_inputs(f.iloc[:80])==(None,None,None)
