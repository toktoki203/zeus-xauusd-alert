from datetime import datetime,timezone,timedelta
from zeus_plan_view import view_plan,compact,chart_lines
from zeus_notify import make_plan,manual_plan_caption
from zeus_v61_snapshot import plan_levels

NOW=datetime(2026,12,30,7,30,tzinfo=timezone.utc)
def fixture():
    return dict(symbol="XAUUSD",source="Twelve Data XAU/USD",data_mode="ALTERNATE",stale=False,closed_at=NOW.isoformat(),timestamp_vn="30/12/2026 14:30",
                v6_plan=dict(status="WATCH",watch_buy_above=3562.10,watch_sell_below=3558.63,amd_phase="MANIPULATION (BSL Judas Sweep)"),
                amd_plan=dict(bias="NEUTRAL_CONTEXT"),snapshot_image="snapshots/XAUUSD_amd_latest.png")

def test_watch_plan_in_caption_chart_same_levels_not_orders():
    d=fixture();p=view_plan("XAUUSD",d)
    assert p["kind"]=="WATCH" and p["ticket"] is None
    c=manual_plan_caption("XAUUSD",d,NOW)
    assert "3,562.10" in c and "3,558.63" in c and "Entry / SL / TP1 / TP2: —" in c
    assert "3,562.10" in " ".join(chart_lines(p)) and "3,558.63" in " ".join(chart_lines(p))
    out,_=make_plan({"assets":{"XAUUSD":d}},{},NOW)
    assert len(out)==1 and "3,562.10" in out[0]["caption"] and "3,558.63" in out[0]["caption"]
    assert "Entry/SL/TP chưa xác nhận" in out[0]["caption"] and len(out[0]["caption"])<=1000

def test_wrong_source_stale_blocked_candidate_missing_values():
    d=fixture()
    d["v6_plan"].update(status="FILTERED_WAIT",setup_candidate=dict(side="BUY",entry=100,sl=99,tp1=101,tp2=102))
    assert view_plan("XAUUSD",d)["kind"]=="WATCH"
    assert "100.00" not in compact("XAUUSD",d)
    d["v6_plan"]["watch_buy_above"]=None; d["v6_plan"]["watch_sell_below"]=float("nan")
    assert view_plan("XAUUSD",d)["levels"]==[]
    assert view_plan("XAUUSD",dict(d,stale=True))["kind"]=="UNAVAILABLE"
    assert view_plan("XAUUSD",dict(d,source="Yahoo GC=F"))["kind"]=="UNAVAILABLE"
    assert "3,562.10" not in manual_plan_caption("XAUUSD",fixture(),NOW+timedelta(hours=1))

def test_exact_ticket_and_chart_no_invented_wrong_basis():
    d=fixture();ticket=dict(side="BUY",entry=3560,sl=3550,tp1=3570,tp2=3580,source_basis="TWELVE_DATA:XAU/USD",state="PENDING")
    d["v6_active"]=ticket
    assert view_plan("XAUUSD",d)["kind"]=="TICKET"
    c=manual_plan_caption("XAUUSD",d,NOW)
    assert all(s in c for s in ("Entry: 3,560.00","Stoploss: 3,550.00","TP1/2: 3,570.00 / 3,580.00"))
    ticket["source_basis"]="OTHER"
    assert view_plan("XAUUSD",d)["kind"]=="WATCH"
    assert "3,550.00" not in manual_plan_caption("XAUUSD",d,NOW)

def test_bitget_veto_long_shows_only_sell_as_watch_not_ticket():
    d=fixture();d.update(symbol="BTCUSD",source="Bitget BTCUSDT USDT-FUTURES perpetual (trade candles)",data_mode="LIVE_API")
    d["v6_plan"].update(status="FILTERED_WAIT",block_reason="EARLY_TRAP_VETO_LONG",watch_buy_above=48600,watch_sell_below=48300)
    p=view_plan("BTCUSD",d)
    assert p["buy"] is None and p["sell"]==48300 and p["ticket"] is None
    assert "BUY >" not in compact("BTCUSD",d) and "SELL <48,300.00" in compact("BTCUSD",d)
    assert plan_levels(d)==[("WATCH < ",48300.0,"#f17680")]
