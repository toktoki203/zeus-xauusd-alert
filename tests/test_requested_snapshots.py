from datetime import datetime,timezone,timedelta
from zeus_notify import append_requested_snapshots,make_plan
NOW=datetime(2026,12,30,9,45,tzinfo=timezone.utc)

def snapshot(now=NOW):
    a=dict(source="Twelve Data XAU/USD",data_mode="ALTERNATE",stale=False,closed_at=now.isoformat(),
           timestamp_vn="30/12 16:45",v6_plan=dict(version="6.0",status="WATCH",watch_buy_above=3562,watch_sell_below=3558),
           snapshot_image="snapshots/XAUUSD_amd_latest.png")
    b=dict(a,source="Bitget BTCUSDT USDT-FUTURES perpetual (trade candles)",data_mode="LIVE_API",
           v6_plan=dict(version="6.1",status="FILTERED_WAIT",block_reason="EARLY_TRAP_VETO_LONG",watch_buy_above=48600,watch_sell_below=48300),
           snapshot_image="snapshots/BTCUSD_amd_latest.png",snapshot_timeframe="M30")
    return dict(assets=dict(XAUUSD=a,BTCUSD=b))

def test_request_core_exact_two_source_locked_images():
    s=snapshot();o,r=append_requested_snapshots(s,NOW,[],{},"core","workflow_dispatch")
    assert len(o)==2 and all(x["require_image"] for x in o)
    assert o[0]["image"]=="snapshots/XAUUSD_amd_latest.png" and "v6.0" in o[0]["caption"]
    assert o[1]["image"]=="snapshots/BTCUSD_amd_latest.png" and "v6.1" in o[1]["caption"] and "ảnh M30" in o[1]["caption"]
    assert "BUY >" not in o[1]["caption"] and "SELL < 48,300.00" in o[1]["caption"]
    assert append_requested_snapshots(s,NOW,[],r,"core","workflow_dispatch")[0]==[]

def test_no_duplicates_or_unrequested_auto_sends():
    s=snapshot()
    assert append_requested_snapshots(s,NOW,[],{},"core","schedule")[0]==[]
    assert append_requested_snapshots(s,NOW,[],{},"none","workflow_dispatch")[0]==[]
    existing=[dict(key="brief",image="snapshots/XAUUSD_amd_latest.png")]
    out,_=append_requested_snapshots(s,NOW,existing,{},"core","workflow_dispatch")
    assert len(out)==2 and out[0]==existing[0] and out[1]["image"].endswith("BTCUSD_amd_latest.png")

def test_stale_wrong_source_missing_image_weekend():
    s=snapshot();s["assets"]["XAUUSD"]["closed_at"]=(NOW-timedelta(minutes=21)).isoformat()
    s["assets"]["BTCUSD"]["source"]="Twelve Data BTC/USD"
    assert append_requested_snapshots(s,NOW,[],{},"core","workflow_dispatch")[0]==[]
    s=snapshot();s["assets"]["BTCUSD"]["snapshot_image"]=None
    assert len(append_requested_snapshots(s,NOW,[],{},"core","workflow_dispatch")[0])==1
    wk=datetime(2027,1,2,9,45,tzinfo=timezone.utc)
    out,_=append_requested_snapshots(snapshot(wk),wk,[],{},"core","workflow_dispatch")
    assert len(out)==1 and "BTCUSD" in out[0]["image"]
