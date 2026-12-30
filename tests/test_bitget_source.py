from datetime import datetime,timezone
import numpy as np
import pandas as pd
import pytest
from unittest.mock import Mock
import zeus_bitget as bg
from zeus_feed_errors import FeedFailure
from zeus_market_policy import BITGET_BTC_BASIS, BITGET_BTC_SOURCE, OKX_BTC_BASIS, source_basis
from zeus_quant_engine import get_bitget
from zeus_v6_tactical import attach_v6_plan
from setup_tracker import save_tracker_state,load_tracker_state

UTC=timezone.utc
T=datetime(2026,12,30,16,1,tzinfo=UTC)


def records(n=420):
    end=int(pd.Timestamp(T).floor("15min").timestamp()*1000)
    # include running candle; should never be accepted.
    rows=[[str(end-i*bg.STEP_MS),"50000","50020","49980","50010","3.1","155031"] for i in range(n)]
    return rows


def test_bitget_paginates_exact_market_closed_base_quote(monkeypatch):
    rows=records(); calls=[]
    def page(endpoint,**params):
        calls.append((endpoint,params))
        if endpoint=="candles":return rows[:100]
        return [r for r in rows if int(r[0])<params["endTime"]][:100]
    monkeypatch.setattr(bg,"_candle_page",page)
    f=bg.candles(T)
    assert len(f)==419 and f.index[-1]==pd.Timestamp(T).floor("15min")
    assert (f.volume==3.1).all() and (f.quote_volume==155031).all()
    assert (f.index.to_series().diff().dropna()==pd.Timedelta(minutes=15)).all()
    assert calls[0]==("candles",{"limit":100})
    # At the next boundary before publication grace, the just-ended bar is not eligible.
    early=bg.candles(T.replace(minute=0,second=30))
    assert early.index[-1]==pd.Timestamp(T).floor("15min")-pd.Timedelta(minutes=15)
    assert all(p["limit"]==100 for _,p in calls[1:])


def test_missing_warmup_gap_and_duplicate(monkeypatch):
    rows=records(150)
    monkeypatch.setattr(bg,"_candle_page",lambda endpoint,**params:rows if endpoint=="candles" else [])
    with pytest.raises(FeedFailure,match="INSUFFICIENT_HISTORY"):bg.candles(T)
    rows=records();rows.pop(10)
    monkeypatch.setattr(bg,"_candle_page",lambda endpoint,**params:rows if endpoint=="candles" else [])
    with pytest.raises(FeedFailure,match="CANDLE_GAPS"):bg.candles(T)
    rows=records(); bad=rows[3].copy();bad[-1]="123";rows.append(bad)
    with pytest.raises(FeedFailure,match="INVALID_CANDLES"):bg.candles(T)


def test_public_endpoint_and_oi_exact_causal_no_confirmation(monkeypatch):
    rows=records(); req=[]
    latest=pd.Timestamp(T).floor("15min")
    def get(endpoint,stage,**params):
        req.append((endpoint,params))
        if endpoint=="candles":return rows
        if endpoint=="history-candles":return []
        return {"list":[{"symbol":"BTCUSDT","timestamp":str(int((latest+pd.Timedelta(minutes=m)).timestamp()*1000)),
                         "openInterest":str(v),"openInterestValue":str(v*50000)}
                        for m,v in [(-30,110),(-15,100),(0,90),(15,999)]]}
    monkeypatch.setattr(bg,"_get",get)
    f=get_bitget(T)
    assert req[0][1]=={"category":"USDT-FUTURES","symbol":"BTCUSDT","interval":"15m","type":"market","limit":100}
    assert req[-1]==("open-interest-history",{"symbol":"BTCUSDT","period":"15m"})
    assert f.oi_base.count()==3 and f.oi_base.iloc[-1]==90
    assert 999 not in f.oi_base.to_list()
    f.loc[latest,"close"]=50100
    result=bg.evidence(f)
    assert result["status"]=="ALIGNED" and result["observation"]=="PRICE_UP_OI_DOWN_SQUEEZE_COMPATIBLE"
    assert result["fake_pump_confirmed"] is False
    assert bg.evidence(f,latest-pd.Timedelta(minutes=60))["status"]=="UNAVAILABLE"
    assert bg.evidence(f)["availability_at_historical_decision"]=="UNVERIFIED"
    assert bg.evidence(f)["causal_entry_feature"] is False
    assert bg.evidence(f)["first_observed_in_fetch_at"] is not None
    monkeypatch.setattr(bg,"_get",lambda *a,**kw: (_ for _ in ()).throw(FeedFailure("NETWORK_TIMEOUT")))
    no=bg.attach_oi(f,T)
    assert no.oi_base.isna().all() and bg.evidence(no)["fake_pump_confirmed"] is False


def test_legacy_okx_and_spot_never_fill_on_bitget(monkeypatch,tmp_path):
    stamps=pd.date_range(end=T,periods=400,freq="15min",tz=UTC)
    f=pd.DataFrame({"open":100.,"high":120.,"low":80.,"close":100.,"volume":2.},index=stamps)
    old=[{"id":"old-okx","symbol":"BTCUSD","state":"PENDING","source_basis":OKX_BTC_BASIS,"side":"BUY","entry":100,"sl":90,"tp1":110,"tp2":120},
         {"id":"old-spot","symbol":"BTCUSD","state":"ACTIVE","source_basis":"TWELVE_DATA:BTC/USD","side":"SELL","entry":100,"sl":110,"tp1":90,"tp2":80}]
    save_tracker_state({"BTCUSD":old},tmp_path/"active_setups.json")
    monkeypatch.setattr("zeus_v6_tactical.compute_v6_tactical",lambda *a,**kw:{"version":"6.1","status":"WAIT","setup_candidate":None})
    d={"source":BITGET_BTC_SOURCE,"data_mode":"LIVE_API","stale":False,"early_reversal":{"M15":{"status":"WAIT"},"M30":{"status":"WAIT"}}}
    attach_v6_plan(d,f,"BTCUSD",T,data_dir=tmp_path)
    s=load_tracker_state(tmp_path/"active_setups.json")
    assert s["BTCUSD_LEGACY_FEED"]==old and s["BTCUSD"]==[]
    assert not d["v6_events"] and d["v6_active"] is None
    assert source_basis("BTCUSD")==BITGET_BTC_BASIS
