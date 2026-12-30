from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest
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

def test_okx_no_fallback_no_fake_snapshot(tmp_path):
    import zeus_quant_engine as z
    from zeus_td_budget import TDBudget
    t=datetime(2026,12,30,15,tzinfo=timezone.utc)
    with patch.multiple(z,DATA=tmp_path,OUT=tmp_path,STATE_FILE=tmp_path/"state.json",AUDIT=tmp_path/"audit.jsonl"), patch.object(z,"now",return_value=t), patch.object(z,"check_td_budget",return_value=TDBudget(6,"QUOTA_OK")), patch.object(z,"get_bitget",side_effect=ValueError("unavailable")) as okx, patch.object(z,"get_twelve",side_effect=ValueError("unavailable")) as td, patch.object(z,"get_proxy",side_effect=AssertionError("proxy prohibited")) as proxy:
        snap=z.run_cycle()
    b=snap["assets"]["BTCUSD"]
    assert b["source"]==z.BITGET_BTC_SOURCE and b["action_gate"]=="WAIT" and b["snapshot_image"] is None and b["entry"] is None
    assert b["v6_plan"]["version"]=="6.1"
    okx.assert_called_once()
    assert not any(a.args[0]=="BTCUSD" for a in td.call_args_list)
    proxy.assert_not_called()

def test_m30_volume_missing_no_fabrication(tmp_path):
    from zeus_v61_snapshot import render_crypto_snapshot
    from zeus_v61_reversal import early_context
    from struct import unpack
    f=climax().drop(columns=["volume"])
    m=m30(f)
    assert len(m)>0 and m.volume.isna().all()
    assert early_context(f)["M15"]["status"]=="NO_VOLUME_OR_WARMUP"
    p=tmp_path/"btc.png"
    render_crypto_snapshot(f,{"early_reversal":early_context(f),"execution_gate":"WAIT"},p)
    assert unpack(">II",p.read_bytes()[16:24])==(1200,680)

def test_snapshot_volume(tmp_path):
    from zeus_v61_snapshot import render_crypto_snapshot
    from zeus_v61_reversal import early_context
    from struct import unpack
    f=climax();p=tmp_path/"btc.png"
    render_crypto_snapshot(f,{"early_reversal":early_context(f),"execution_gate":"WAIT"},p)
    assert unpack(">II",p.read_bytes()[16:24])==(1200,680)

def candidate(side="SELL",ev=.15):
    return dict(id="BTCUSD:test:"+side,side=side,mc_ev_eff_r=ev,mc_lcb_95_r=.02,rr_net=2.1,cost_usd=.5,risk=10)

def test_okx_guard_and_source(tmp_path):
    from zeus_quant_engine import BITGET_BTC_SOURCE,BITGET_BTC_BASIS
    from zeus_v6_tactical import attach_v6_plan
    f=make_bars(); t=f.index[-1].to_pydatetime()
    for side,st,ev,expected in [
        ("BUY","PUMP_WATCH",.15,"EARLY_TRAP_VETO_LONG"),
        ("SELL","PUMP_FAIL",.15,"WAIT_MSS_FVG"),
        ("SELL","NO_VOLUME_OR_WARMUP",.15,"BITGET_VOLUME_UNAVAILABLE_OR_WARMUP"),
        ("SELL","MSS_FVG_CONFIRMED",-.1,"BTC_RESEARCH_COST_EV_GATE"),
        ("SELL","MSS_FVG_CONFIRMED",.15,None)]:
        d=dict(source=BITGET_BTC_SOURCE,data_mode="LIVE_API",stale=False,early_reversal={
            "M15":{"status":st,"veto_long":st=="PUMP_WATCH"},
            "M30":{"status":"WAIT","veto_long":False}})
        c=candidate(side,ev); v6=dict(version="6.1",status="SIGNAL_"+side,setup=c,setup_candidate=c)
        with patch("zeus_v6_tactical.compute_v6_tactical",return_value=v6):
            attach_v6_plan(d,f,"BTCUSD",t,data_dir=tmp_path,offline=True)
        if expected:
            assert d["v6_plan"]["block_reason"]==expected and d["v6_plan"]["setup_candidate"] is None
        else:
            assert d["v6_plan"]["setup_candidate"]["source_basis"]==BITGET_BTC_BASIS
            assert d["v6_plan"]["setup_candidate"]["id"].endswith(":BITGET_PERP")

def test_unverified_crypto_not_track(tmp_path):
    from zeus_v6_tactical import attach_v6_plan
    f=make_bars(); d=dict(source="CSV",data_mode="CSV_REPLAY",stale=False)
    c=candidate(); v6=dict(version="6.1",setup=c,setup_candidate=c)
    with patch("zeus_v6_tactical.compute_v6_tactical",return_value=v6):
        attach_v6_plan(d,f,"BTCUSD",f.index[-1].to_pydatetime(),data_dir=tmp_path)
    assert d["v6_plan"]["setup_candidate"] is None and not (tmp_path/"active_setups.json").exists()
