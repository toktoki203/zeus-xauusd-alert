from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest
from zeus_bybit import get_bybit, merge_oi, oi_context, BybitFeedError, SOURCE
from zeus_v61_reversal import compute_reversal, m30

def make_bars():
    ix=pd.date_range("2026-12-25T00:15:00Z",periods=64,freq="15min")
    c=100+np.arange(len(ix))*.03
    return pd.DataFrame({"open":c-.03,"high":c+.18,"low":c-.18,"close":c,"volume":100.},index=ix)

def climax():
    f=make_bars();f.iloc[-4]=[101.8,105,101.6,102.2,350]
    f.iloc[-3]=[102.2,104.95,102.0,104.7,100]
    f.iloc[-2]=[104.7,105.0,100.0,100.2,160]
    f.iloc[-1]=[100.2,100.3,99.0,99.9,100]
    return f

def test_pump_closed_sequence_and_prefix():
    f=climax();a=compute_reversal(f.iloc[:-3]); assert a["events"][-1]["kind"]=="PUMP_WATCH"
    full=compute_reversal(f)
    assert any(x["kind"]=="PUMP_FAIL" for x in full["events"])
    assert [x for x in full["events"] if pd.Timestamp(x["closed_at"])<=f.index[-4]]==a["events"]
    assert a["events"][-1]["rvol"]==3.5
    assert all(pd.Timestamp(x["closed_at"])<=f.index[-1] for x in full["events"])
    assert compute_reversal(f.assign(volume=np.nan))["status"]=="NO_VOLUME_OR_WARMUP"

def test_breakout_invalidation_and_equality():
    f=climax().iloc[:-2].copy()
    last=f.index[-1];f.loc[last]=[102.2,106.0,102.1,105.8,250]
    events=compute_reversal(f)["events"]
    assert any(e["kind"]=="INVALID" for e in events) and not any(e["kind"]=="PUMP_FAIL" for e in events)
    f=climax().iloc[:-1].copy()
    boundary=float(f.low.iloc[-5:-1].min())
    f.iloc[-1]=[104.7,105.0,boundary-.5,boundary,160]
    assert not any(e["kind"]=="PUMP_FAIL" for e in compute_reversal(f)["events"])

def test_bybit_pages_and_closed_time():
    t=pd.Timestamp("2026-12-26T05:36:00Z")
    calls=[]
    def fake(endpoint,params):
        calls.append(params)
        end=params["end"]//900000*900000
        rows=[[str(end-i*900000),"50000","50100","49900","50010","10","500000"] for i in range(params["limit"])]
        return {"symbol":"BTCUSDT","category":"linear","list":rows},int(t.timestamp()*1000)
    with patch("zeus_bybit._get",side_effect=fake):
        got=get_bybit(t,wanted=2200)
    assert len(got)==2200 and got.index[-1]==pd.Timestamp("2026-12-26T05:30:00Z")
    assert got.index.is_monotonic_increasing and len(calls)==3
    assert all(x["symbol"]=="BTCUSDT" and x["category"]=="linear" for x in calls)

def test_oi_only_backward():
    f=make_bars().tail(3)
    oi=pd.Series([100.,90.,999.],index=[f.index[0],f.index[1],f.index[-1]+pd.Timedelta(minutes=1)])
    m=merge_oi(f,oi)
    assert m.oi_btc.iloc[-1]==90. and m.oi_timestamp.iloc[-1]<=f.index[-1]
    assert oi_context(f,oi)["status"]=="OI_UNAVAILABLE_OR_STALE"
    m30f=m30(make_bars().iloc[:-1]); assert (m30f.index.minute.isin([0,30])).all()

def test_no_fallback_no_fake_snapshot(tmp_path):
    import zeus_quant_engine as z
    with patch.multiple(z,DATA=tmp_path,OUT=tmp_path,STATE_FILE=tmp_path/"state.json",AUDIT=tmp_path/"audit.jsonl"),          patch("zeus_bybit.get_bybit",side_effect=BybitFeedError("HTTP 403")),          patch.object(z,"get_okx",side_effect=AssertionError("OKX forbidden")) as fallback,          patch.object(z,"get_twelve",side_effect=ValueError("other assets unavailable")) as td,          patch.object(z,"get_proxy",side_effect=AssertionError("proxy prohibited")):
        s=z.run_cycle()
    b=s["assets"]["BTCUSD"]
    assert b["source"]==SOURCE and b["action_gate"]=="WAIT" and b["snapshot_image"] is None and b["entry"] is None
    assert "403" in b["reason"] and not fallback.called and all(a.args[0]!="BTCUSD" for a in td.call_args_list)

def test_snapshot_synthetic(tmp_path):
    from zeus_v61_snapshot import render_crypto_snapshot
    from zeus_v61_reversal import early_context
    from struct import unpack
    f=climax();p=tmp_path/"btc.png"
    render_crypto_snapshot(f,{"early_reversal":early_context(f),"execution_gate":"WAIT","open_interest":{"status":"OI_UNAVAILABLE_OR_STALE"}},p)
    assert unpack(">II",p.read_bytes()[16:24])==(1200,680)

def test_public_ticker_response_and_stale():
    from zeus_bybit import get_ticker
    t=pd.Timestamp("2026-12-26T05:36:00Z")
    row={"category":"linear","list":[{"symbol":"BTCUSDT","lastPrice":"50123.45"}]}
    with patch("zeus_bybit._get",return_value=(row,int(t.timestamp()*1000))) as req:
        q=get_ticker(t)
        assert q["last_price"]==50123.45 and q["api_time"]==t.isoformat()
        req.assert_called_once_with("tickers",{"category":"linear","symbol":"BTCUSDT"})
    with patch("zeus_bybit._get",return_value=(row,int(t.timestamp()*1000)-121000)):
        with pytest.raises(BybitFeedError,match="TICKER_CLOCK_MISMATCH"):get_ticker(t)
    with patch("zeus_bybit._get",return_value=({"category":"linear","list":[{"symbol":"ETHUSDT","lastPrice":"123"}]},int(t.timestamp()*1000))):
        with pytest.raises(BybitFeedError,match="TICKER_INSTRUMENT_MISMATCH"):get_ticker(t)

def test_get_ticker_response_schema_no_top_level_symbol():
    from zeus_bybit import get_ticker
    from unittest.mock import MagicMock
    import io,json
    t=pd.Timestamp("2026-12-26T05:36:00Z")
    response=MagicMock()
    response.__enter__.return_value=io.StringIO(json.dumps({"retCode":0,"time":int(t.timestamp()*1000),"result":{"category":"linear","list":[{"symbol":"BTCUSDT","lastPrice":"50123.45"}]}}))
    with patch("zeus_bybit.urlopen",return_value=response) as request:
        assert get_ticker(t)["last_price"]==50123.45
        assert request.call_args.args[0].full_url.startswith("https://api.bybit.com/v5/market/tickers?")

def test_oi_elapsed_and_historical_availability():
    f=make_bars().tail(2)
    oi=pd.Series([100.,90.], index=[f.index[0]-pd.Timedelta(minutes=15),f.index[-1]])
    oi.attrs["retrieved_at"]="2026-12-26T05:36:00Z"
    context=oi_context(f,oi)
    assert context["delta_pct"]==-10.0 and context["oi_elapsed_minutes"]==30
    assert context["price_oi_aligned"] is False and context["interpretation"]=="CONTEXT_ONLY"
    assert context["retrieved_at"]==oi.attrs["retrieved_at"] and "unverified" in context["availability"]
