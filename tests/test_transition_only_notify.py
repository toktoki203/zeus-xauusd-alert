from datetime import datetime,timedelta,timezone
from zeus_notify import make_plan

NOW=datetime(2026,12,23,5,5,tzinfo=timezone.utc)

def test_transition_only_has_exact_levels_and_dedup():
    setup={"id":"x:SELL","symbol":"XAUUSD","side":"SELL","entry":3600.,"sl":3612.,"tp1":3588.,"tp2":3575.,"zone_tag":"FVG 50%","regime":"QUANTUM_EXPANSION","source_basis":"TWELVE_DATA:XAU/USD"}
    other={**setup,"id":"later:BUY","side":"BUY","entry":4100.}
    d={"source":"Twelve Data XAU/USD","closed_at":NOW.isoformat(),"data_mode":"ALTERNATE","stale":False,"action_gate":"WAIT","v6_active":other,
       "v6_plan":{},"v6_events":[{"event_id":"x:SELL:SL_HIT","kind":"SL_HIT","symbol":"XAUUSD","closed_at":NOW.isoformat(),"event_setup":setup},
                                 {"event_id":"watch:EARLY_REVERSAL","kind":"EARLY_REVERSAL","closed_at":NOW.isoformat()},
                                 {"event_id":"missing:NEW_SETUP","kind":"NEW_SETUP","closed_at":NOW.isoformat()},
                                 {"event_id":"x:SELL:TP1_HIT","kind":"TP1_HIT","closed_at":(NOW-timedelta(hours=3)).isoformat(),"event_setup":setup}]}
    snap={"assets":{"XAUUSD":d}}
    o,r=make_plan(snap,{},NOW)
    assert len(o)==1 and "GIÁ CHẠM SL" in o[0]["caption"] and "3,600.00" in o[0]["caption"]
    assert "4,100.00" not in o[0]["caption"] and "không xác nhận khớp broker" in o[0]["caption"]
    assert len(o[0]["caption"].splitlines())==6
    assert make_plan(snap,r,NOW)[0]==[]


def test_new_setup_and_weekend_no_noncrypto_events():
    weekend=datetime(2026,12,26,4,0,tzinfo=timezone.utc)
    def asset(sym,source,mode,basis=None):
        setup={"id":sym+":BUY","symbol":sym,"side":"BUY","entry":100.,"sl":90.,"tp1":115.,"tp2":125.,"zone_tag":"FVG 50%","regime":"QUANTUM_EXPANSION","source_basis":basis}
        return {"source":source,"closed_at":weekend.isoformat(),"data_mode":mode,"stale":False,"v6_events":[{"event_id":setup["id"]+":NEW_SETUP","kind":"NEW_SETUP","symbol":sym,"closed_at":weekend.isoformat(),"event_setup":setup}],"v6_plan":{},"v6_active":setup}
    s={"assets":{"XAUUSD":asset("XAUUSD","Twelve Data XAU/USD","ALTERNATE","TWELVE_DATA:XAU/USD"),"BTCUSD":asset("BTCUSD","Bitget BTCUSDT USDT-FUTURES perpetual (trade candles)","LIVE_API","BITGET:USDT-FUTURES:BTCUSDT:TRADES")}}
    o,_=make_plan(s,{},weekend)
    assert len(o)==1 and "Bitget BTCUSDT USDT-FUTURES perpetual" in o[0]["caption"] and "XAUUSD" not in o[0]["caption"]
    s["assets"]["BTCUSD"]["v6_events"][0]["event_setup"]["source_basis"]="TWELVE_DATA:BTC/USD"
    assert make_plan(s,{},weekend)[0]==[]


def test_wrong_instrument_explicitly_blocks_summary_and_event():
    t=datetime(2026,12,23,7,30,tzinfo=timezone.utc)
    setup={"id":"x:BUY","symbol":"XAUUSD","side":"BUY","entry":100.,"sl":90.,"tp1":120.,"tp2":125.,"source_basis":"TWELVE_DATA:XAU/USD"}
    d={"source":"Twelve Data NDX","closed_at":t.isoformat(),"data_mode":"ALTERNATE","stale":False,"v6_active":setup,
       "v6_events":[{"event_id":"x:BUY:NEW_SETUP","kind":"NEW_SETUP","closed_at":t.isoformat(),"event_setup":setup}],"snapshot_image":"snapshots/XAUUSD_amd_latest.png"}
    out,_=make_plan({"assets":{"XAUUSD":d}},{},t)
    assert len(out)==1 and "Nguồn sai/thiếu" in out[0]["caption"]
    xau_line=next(s for s in out[0]["caption"].splitlines() if s.startswith("· XAUUSD:"))
    assert "Twelve Data NDX" not in xau_line and "SETUP MÔ PHỎNG MỚI" not in out[0]["caption"] and out[0]["image"] is None
