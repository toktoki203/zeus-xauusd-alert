"""Display contracts only; no live Telegram or market-data requests."""
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch, Mock
from zeus_v6_tactical import enhance_notify_plan, telegram_plain
from zeus_notify import send_plan

def fixture():
    t=datetime(2026,12,24,3,45,tzinfo=timezone.utc)
    setup=dict(id="XAUUSD:sample:BUY", side="BUY", state="PENDING",
               zone_tag="FVG 50%", entry=3627., sl=3617.85, tp1=3638.44, tp2=3648.50,
               rr_net=2.14,wkb_reject_pct=93.)
    event=dict(event_id=setup["id"]+":NEW_SETUP",kind="NEW_SETUP",
               text="🎯 <b>NEW SETUP XAUUSD BUY</b> • Entry <code>3,627.00</code>")
    d=dict(timestamp_vn="24/12/2026 10:45",source="Twelve Data XAU/USD",
           data_mode="ALTERNATE",stale=False,action_gate="WAIT",
           v6_plan=dict(status="SIGNAL_BUY",setup=setup,setup_candidate=setup),
           v6_active=setup,v6_events=[event],snapshot_image="snapshots/XAUUSD_amd_latest.png")
    return t,{"assets":{"XAUUSD":d}}

def test_new_setup_single_ticket_and_label():
    t,snap=fixture()
    o,r=enhance_notify_plan(snap,{},t,[],{})
    assert len(o)==1
    c=o[0]["caption"]
    for x in ("3,627.00","3,617.85","3,638.44","3,648.50"):
        assert c.count(x)==1
    assert "M15" in c and "GMT+7" in c and "không phải OANDA" in c
    assert "CHỜ GIÁ VỀ ENTRY" in c and "Gate thực thi: WAIT" in c
    assert "<b>" not in c and "<code>" not in c and "0.01 lot" not in c
    assert "không xác nhận khớp broker" in c
    assert len(c)<=1000
    assert enhance_notify_plan(snap,r,t,[],{})[0]==[]

def test_session_merge_preserves_exact_identity_and_gate():
    t,snap=fixture()
    o,r=enhance_notify_plan(snap,{},t,[{"key":"DAILY:XAUUSD","caption":"ZEUS v4.3+ · XAUUSD AMD NGÀY / WAIT\nDaily Open 3,600.00 · tạm tính","image":"snapshots/XAUUSD_amd_latest.png","require_image":True}],{})
    assert len(o)==1 and o[0]["require_image"] and "AMD NGÀY" in o[0]["caption"]
    assert "WAIT" in o[0]["caption"] and "tạm tính" in o[0]["caption"]
    assert o[0]["caption"].count("3,627.00")==1
    assert len(r)==1

def test_pending_unrelated_candidate_is_not_mislabeled():
    t,snap=fixture()
    d=snap["assets"]["XAUUSD"]
    other=dict(d["v6_active"],id="other",side="SELL",entry=3690.)
    d["v6_active"]=other
    o,r=enhance_notify_plan(snap,{},t,[],{})
    c=o[0]["caption"]
    assert "ỨNG VIÊN" in c and "3,627.00" in c and "3,690.00" not in c

def test_fill_is_only_chart_touch():
    t,snap=fixture()
    d=snap["assets"]["XAUUSD"]
    d["v6_events"]=[dict(event_id="x:FILLED",kind="FILLED",text="<b>BUY</b>: ĐÃ KHỚP tại <code>3,627.00</code>")]
    o,_=enhance_notify_plan(snap,{},t,[],{})
    assert "GIÁ CHẠM ENTRY" in o[0]["caption"] and "broker" in o[0]["caption"]
    assert "ĐÃ KHỚP" not in o[0]["caption"] and "<code>" not in o[0]["caption"]

def test_legacy_markup_removed_at_transport():
    resp=Mock(status_code=200)
    resp.json.return_value={"ok":True,"result":{"message_id":1}}
    with patch("zeus_notify.requests.post",return_value=resp) as post:
        send_plan([{"caption":"<b>WAIT</b> &amp; <code>12</code>","image":None}],"TEST","CHAT")
        assert post.call_args.kwargs["json"]["text"]=="WAIT & 12"
        assert "parse_mode" not in post.call_args.kwargs["json"]
    assert telegram_plain("M15 < 3670")=="M15 < 3670"


def test_session_watch_retains_source_and_wait():
    t,snap=fixture()
    d=snap["assets"]["XAUUSD"]
    d["v6_active"]=None
    d["v6_events"]=[]
    d["v6_plan"]={"status":"WATCH","watch_buy_above":3635.7,"watch_sell_below":3617.85}
    base="ZEUS · XAUUSD | TRONG PHIÊN London\nWAIT / NGHIÊN CỨU · Nguồn Twelve Data XAU/USD (không phải OANDA)\nGiá 3,634.76 · Nến M15 đóng 10:45"
    o,_=enhance_notify_plan(snap,{},t,[{"caption":base,"image":"snapshots/XAUUSD_amd_latest.png"}],{})
    c=o[0]["caption"]
    assert "không phải OANDA" in c and "WAIT" in c and "M15" in c
    assert "Entry:" not in c
