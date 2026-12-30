from datetime import datetime, timezone
import json
from unittest.mock import Mock, patch
import pandas as pd
import numpy as np
import pytest

from zeus_market_policy import (CORE_SYMBOLS, FOREX_SYMBOLS, SYMBOLS, TD,
                                BITGET_BTC_SOURCE, BITGET_BTC_BASIS,
                                source_label, market_status, is_crypto_only,
                                research_bar_allowed, forex_window, fallback_status)
from zeus_td_budget import TDBudget, TDQuotaBlocked
import zeus_quant_engine as z

def at(s):
    return pd.Timestamp(s).to_pydatetime()

def bars(end="2026-12-30T15:00Z", n=640):
    ix=pd.date_range(end=end,periods=n,freq="15min")
    c=100+np.sin(np.arange(n)/10)+np.arange(n)*.01
    return pd.DataFrame(dict(open=c-.05,high=c+.2,low=c-.2,close=c,volume=np.full(n,22.)),index=ix)

@pytest.mark.parametrize("before,boundary,reopen",[
    ("2026-12-18T21:59Z","2026-12-18T22:00Z","2026-12-20T22:00Z"),
    ("2026-07-10T20:59Z","2026-07-10T21:00Z","2026-07-12T21:00Z"),
])
def test_dst_weekend_boundary(before,boundary,reopen):
    assert not is_crypto_only(at(before))
    assert is_crypto_only(at(boundary))
    assert not is_crypto_only(at(reopen))
    for sym in SYMBOLS:
        assert market_status(sym,at(boundary))[0]==("OPEN" if sym=="BTCUSD" else "MARKET_CLOSED")

def test_ndx_holiday_early_close_and_final_catch():
    assert market_status("USTEC",at("2026-12-25T15:00Z"))[0]=="MARKET_CLOSED"
    assert market_status("USTEC",at("2026-12-24T17:59Z"))[0]=="OPEN" # 12:59 ET
    assert market_status("USTEC",at("2026-12-24T18:00:30Z"))[0]=="MARKET_CLOSED"
    assert market_status("USTEC",at("2026-12-24T18:01Z"))[0]=="CLOSE_ONLY"
    assert market_status("USTEC",at("2026-12-24T18:21Z"))[0]=="MARKET_CLOSED"
    assert market_status("USTEC",at("2026-12-30T15:00Z"))[0]=="OPEN"
    assert market_status("USTEC",at("2026-12-30T14:40Z"))[0]=="MARKET_CLOSED"
    assert market_status("USTEC",at("2026-12-30T21:01Z"))[0]=="CLOSE_ONLY"
    assert market_status("USTEC",at("2028-01-05T15:00Z"))[0]=="CALENDAR_UNVERIFIED"

def test_spot_history_excludes_closed_market_bars():
    assert not research_bar_allowed("USOIL",at("2026-12-19T12:00Z")) # Saturday
    assert not research_bar_allowed("XAUUSD",at("2026-12-30T22:15Z")) # after 17 ET pause
    assert research_bar_allowed("XAUUSD",at("2026-12-30T22:00Z")) # final candle closes at pause
    assert research_bar_allowed("USOIL",at("2026-12-30T23:15Z")) # first candle after 18 ET
    assert not research_bar_allowed("USTEC",at("2026-12-30T21:15Z")) # after regular session
    assert research_bar_allowed("USTEC",at("2026-12-30T21:00Z"))
    assert not research_bar_allowed("EURUSD",at("2026-12-25T14:00Z"))

def test_twelve_budget_caps_and_429():
    b=TDBudget.from_usage(dict(current_usage=1,plan_limit=8,daily_usage=795,plan_daily_limit=800))
    assert b.allowed==4
    b.consume(); b.block()
    with pytest.raises(TDQuotaBlocked): b.consume()
    assert b.attempted==1
    assert TDBudget.from_usage(dict(current_usage=1,plan_limit=8)).allowed==0
    assert TDBudget.from_usage(dict(current_usage=8,plan_limit=8,daily_usage=2,plan_daily_limit=800)).allowed==0
    assert TDBudget.from_usage(dict(current_usage=0,plan_limit=8,daily_usage=800,plan_daily_limit=800)).allowed==0

def test_twelve_metadata_and_closed_session_filter(monkeypatch):
    monkeypatch.setenv("TWELVE_DATA_API_KEY","not-a-real-credential")
    t=at("2026-12-30T15:00:30Z")
    raw=bars(end="2026-12-30T15:15Z",n=1100).drop(columns=["volume"])
    values=[]
    for stamp,row in raw.iterrows():
        values.append(dict(datetime=(stamp-pd.Timedelta(minutes=15)).strftime("%Y-%m-%d %H:%M:%S"),
                           **{k:str(v) for k,v in row.items()}))
    response=Mock(status_code=200)
    response.json.return_value={"meta":{"symbol":"WTI/USD","interval":"15min"},"values":values}
    with patch("requests.get",return_value=response) as req:
        f=z.get_twelve("USOIL",t)
    assert f.index[-1]==pd.Timestamp("2026-12-30T14:45Z")
    assert "volume" not in f and all(research_bar_allowed("USOIL",x.to_pydatetime()) for x in f.index)
    assert req.call_args.kwargs["params"]["symbol"]=="WTI/USD"
    assert "apikey" not in req.call_args.kwargs["params"]
    response.json.return_value={"meta":{"symbol":"CL=F","interval":"15min"},"values":values}
    with patch("requests.get",return_value=response):
        with pytest.raises(ValueError): z.get_twelve("USOIL",t)
    response.status_code=429
    with patch("requests.get",return_value=response):
        with pytest.raises(TDQuotaBlocked): z.get_twelve("USOIL",t)

def test_okx_closed_contract_volume_and_no_future():
    t=at("2026-12-30T15:00Z")
    f=bars(end="2026-12-30T15:15Z",n=600)
    rows=[]
    for stamp,row in f.iloc[::-1].iterrows():
        rows.append([str(int((stamp-pd.Timedelta(minutes=15)).timestamp()*1000)),
                     *[str(row[k]) for k in ("open","high","low","close")], "123", "0","0","1"])
    # A later API record (even confirm=1) must not enter the pipeline.
    def page(path,**kw):
        if path=="candles": return rows[:300]
        return [r for r in rows if int(r[0])<kw["after"]][:100]
    with patch.object(z,"_okx_page",side_effect=page):
        df=z.get_okx(t)
    assert df.index[-1]==pd.Timestamp(t) and (df.volume==123).all()
    assert df.index.is_monotonic_increasing
    rows[1][-1]="0"
    with patch.object(z,"_okx_page",side_effect=page):
        # current bar is now unconfirmed; previous confirmed bar is latest
        df=z.get_okx(t)
    assert df.index[-1]==pd.Timestamp(t)-pd.Timedelta(minutes=15)

def env_patch(tmp_path):
    return patch.multiple(z,DATA=tmp_path,OUT=tmp_path,STATE_FILE=tmp_path/"state.json",AUDIT=tmp_path/"audit.jsonl")

def test_weekend_never_requests_nor_computes_other_assets(tmp_path):
    with env_patch(tmp_path), patch.object(z,"now",return_value=at("2026-12-26T08:00Z")), patch.object(z,"get_bitget",side_effect=ValueError) as okx, patch.object(z,"get_twelve") as td, patch.object(z,"check_td_budget") as budget, patch.object(z,"get_proxy") as proxy, patch.object(z,"scan_one") as compute:
        s=z.run_cycle()
    okx.assert_called_once(); td.assert_not_called(); budget.assert_not_called(); proxy.assert_not_called(); compute.assert_not_called()
    assert set(s["assets"])==set(CORE_SYMBOLS)
    assert all(s["assets"][sym]["data_mode"]=="MARKET_CLOSED" for sym in CORE_SYMBOLS if sym!="BTCUSD")
    assert s["assets"]["BTCUSD"]["source"]==BITGET_BTC_SOURCE
    assert s["scan_policy"]["twelve_symbol_requests"]==0

def test_quota_abort_no_yahoo_or_local_csv_fallback(tmp_path,monkeypatch):
    monkeypatch.setenv("ZEUS_ENABLE_PROXY","1")
    (tmp_path/"XAUUSD_M15.csv").write_text("not,provider,data")
    t=at("2026-12-30T15:00Z")
    with env_patch(tmp_path), patch.object(z,"now",return_value=t), patch.object(z,"get_bitget",side_effect=ValueError), patch.object(z,"check_td_budget",return_value=TDBudget(6,"QUOTA_OK")), patch.object(z,"get_twelve",side_effect=TDQuotaBlocked("rate limit")) as td, patch.object(z,"get_proxy") as proxy,patch.object(z,"load_csv") as csv:
        s=z.run_cycle()
    td.assert_called_once_with("XAUUSD",t); proxy.assert_not_called();csv.assert_not_called()
    assert s["assets"]["USTEC"]["data_mode"]=="QUOTA_BLOCKED"
    assert s["assets"]["USOIL"]["data_mode"]=="QUOTA_BLOCKED"
    assert s["scan_policy"]["forex_fallback"]=="CORE_FEED_NOT_VERIFIED"
    assert s["scan_policy"]["twelve_symbol_requests"]==1

def fake_asset(sym,*,mode=None,stale=False,plan=None):
    return dict(data_mode=mode or ("LIVE_API" if sym=="BTCUSD" else "ALTERNATE"),
                source=source_label(sym),stale=stale,action_gate="WAIT",v6_plan=plan or {"status":"WATCH"})

def test_fallback_gate_fresh_flat_scheduled_close_and_legacy():
    t=at("2026-12-30T08:00Z")
    a={s:fake_asset(s) for s in CORE_SYMBOLS}
    a["USTEC"]=fake_asset("USTEC",mode="MARKET_CLOSED",stale=True)
    assert fallback_status(a,{}, {},t)==(True,"CORE_FLAT")
    bad=dict(a, USOIL=fake_asset("USOIL",mode="NO_FEED",stale=True))
    assert not fallback_status(bad,{}, {},t)[0]
    eligible=dict(a, BTCUSD=fake_asset("BTCUSD",plan={"setup_candidate":{"id":"x"}}))
    assert not fallback_status(eligible,{}, {},t)[0]
    for previous,cur in [({"USTEC":[{"state":"PENDING"}]},{}),({},{"BTCUSD":[{"state":"ACTIVE"}]}),({"BTCUSD_LEGACY_FEED":[{"state":"PENDING"}]},{}),(None,{})]:
        assert not fallback_status(a,previous,cur,t)[0]
    assert not fallback_status(a,{}, {},at("2026-12-26T09:00Z"))[0]

def test_legacy_crypto_and_unlabelled_trackers_never_cross_source(tmp_path):
    from zeus_v6_tactical import attach_v6_plan
    from setup_tracker import save_tracker_state,load_tracker_state
    f=bars(n=640)
    legacy=[{"id":"td-1","state":"ACTIVE","source_basis":"TWELVE_DATA:BTC/USD"},
            {"id":"unknown","state":"PENDING"}]
    path=tmp_path/"active_setups.json";save_tracker_state({"BTCUSD":legacy},path)
    snap=dict(source=BITGET_BTC_SOURCE,data_mode="LIVE_API",stale=False,early_reversal={"M15":{"status":"WAIT"},"M30":{"status":"WAIT"}})
    with patch("zeus_v6_tactical.compute_v6_tactical",return_value={"status":"WATCH","verdict":"WAIT","setup_candidate":None}):
        attach_v6_plan(snap,f,"BTCUSD",f.index[-1].to_pydatetime(),data_dir=tmp_path)
    state=load_tracker_state(path)
    assert state["BTCUSD"]==[] and state["BTCUSD_LEGACY_FEED"]==legacy
    assert snap["v6_events"]==[] and snap["legacy_feed_paused"]==2

def test_uncalibrated_assets_no_tactical_price_assumptions():
    from zeus_v6_tactical import compute_v6_tactical
    for sym in ("USOIL",*FOREX_SYMBOLS):
        d=compute_v6_tactical(pd.DataFrame(),{},sym,at("2026-12-30T15:00Z"))
        assert d["status"]=="WAIT_UNCALIBRATED_INSTRUMENT" and d["setup_candidate"] is None

def test_close_observation_does_not_register_new_setup(tmp_path):
    from zeus_v6_tactical import attach_v6_plan
    f=bars(n=640)
    d=dict(source="Twelve Data NDX",data_mode="ALTERNATE",stale=False,scan_phase="CLOSE_ONLY")
    c={"id":"x","side":"BUY","setup_candidate":None}
    with patch("zeus_v6_tactical.compute_v6_tactical",return_value=dict(status="SIGNAL_BUY",setup=c,setup_candidate=c)):
        attach_v6_plan(d,f,"USTEC",f.index[-1].to_pydatetime(),data_dir=tmp_path)
    assert d["v6_plan"]["status"]=="WAIT_MARKET_CLOSED" and d["v6_plan"]["setup_candidate"] is None
    assert not d["v6_events"]

def test_aggregate_preserves_real_volume_without_zero_imputation():
    f=bars(end="2026-12-30T15:00Z",n=8)
    h=z.aggregate(f,1)
    assert len(h)==2 and (h.volume==88).all()
    f.iloc[-1,f.columns.get_loc("volume")]=np.nan
    h=z.aggregate(f,1)
    assert h.volume.iloc[0]==88 and pd.isna(h.volume.iloc[-1])

def test_whole_cycle_forex_fallback_when_core_flat_and_ndx_closed(tmp_path):
    t=at("2026-12-30T08:00Z") # London; NDX cash market closed
    f=bars(end="2026-12-30T07:45Z",n=640)
    called=[]
    def fetch(sym,now):
        called.append(sym); return f
    with env_patch(tmp_path), patch.object(z,"now",return_value=t),patch.object(z,"get_bitget",return_value=f) as okx,patch.object(z,"check_td_budget",return_value=TDBudget(6,"QUOTA_OK")),patch.object(z,"get_twelve",side_effect=fetch),patch.object(z,"simulate",return_value=((1.,2.,3.),(1.,2.,3.))), patch("zeus_v6_tactical.compute_v6_tactical",return_value={"version":"6.0","status":"WATCH","verdict":"WAIT","setup_candidate":None}),patch("zeus_amd_forward.render_forward",return_value=True),patch("zeus_v61_snapshot.render_crypto_snapshot"),patch("zeus_visual_snapshot.render_distribution_card"),patch("zeus_visual_snapshot.render_4layer_structural_card"):
        snap=z.run_cycle()
    assert called==["XAUUSD","USOIL",*FOREX_SYMBOLS], [(s,a.get("reason")) for s,a in snap["assets"].items()]
    okx.assert_called_once()
    assert snap["assets"]["USTEC"]["data_mode"]=="MARKET_CLOSED"
    assert snap["assets"]["BTCUSD"]["source"]==BITGET_BTC_SOURCE
    assert snap["assets"]["BTCUSD"]["provenance"]["volume_basis"]=="Bitget BTC base trade volume"
    assert snap["scan_policy"]["forex_fallback"]=="CORE_FLAT"
    assert snap["scan_policy"]["twelve_symbol_requests"]==5
    assert not any(a.get("entry") is not None for a in snap["assets"].values())

def test_manual_explicit_symbol_no_tracker_write_and_no_fallback(tmp_path):
    t=at("2026-12-30T15:00Z")
    f=bars(end="2026-12-30T14:45Z",n=640)
    tracker=tmp_path/"active_setups.json";tracker.write_text('{"XAUUSD":[{"id":"old","state":"ACTIVE"}]}')
    previous=tracker.read_bytes()
    with env_patch(tmp_path),patch.object(z,"now",return_value=t),patch.object(z,"get_bitget") as okx,patch.object(z,"check_td_budget",return_value=TDBudget(6,"QUOTA_OK")),patch.object(z,"get_twelve",return_value=f) as td,patch.object(z,"simulate",return_value=((1.,2.,3.),(1.,2.,3.))),patch("zeus_v6_tactical.compute_v6_tactical",return_value={"version":"6.0","status":"WATCH","verdict":"WAIT","setup_candidate":None}),patch("zeus_amd_forward.render_forward",return_value=True),patch("zeus_visual_snapshot.render_distribution_card"),patch("zeus_visual_snapshot.render_4layer_structural_card"):
        s=z.run_cycle(symbols=["XAUUSD"],persist_tracker=False)
    assert set(s["assets"])=={"XAUUSD"}
    td.assert_called_once_with("XAUUSD",t);okx.assert_not_called()
    assert tracker.read_bytes()==previous and s["assets"]["XAUUSD"]["v6_events"]==[]


def test_operator_held_feed_does_not_call_provider(tmp_path,monkeypatch):
    monkeypatch.setenv("ZEUS_FEED_HOLD","BTCUSD,USOIL")
    t=at("2026-12-30T03:30Z")
    with env_patch(tmp_path), patch.object(z,"now",return_value=t), patch.object(z,"get_bitget") as okx, patch.object(z,"get_twelve") as td, patch.object(z,"check_td_budget") as budget:
        s=z.run_cycle(symbols=("BTCUSD","USOIL"))
    okx.assert_not_called(); td.assert_not_called(); budget.assert_not_called()
    assert all(s["assets"][sym]["data_mode"]=="NO_FEED" for sym in ("BTCUSD","USOIL"))
