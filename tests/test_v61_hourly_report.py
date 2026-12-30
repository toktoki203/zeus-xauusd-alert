"""The hourly heartbeat reports v6.1 even if no actionable setup exists."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from zeus_hourly_report import build_report, btc_lines

NOW = datetime(2026, 12, 27, 1, 20, tzinfo=timezone.utc)
T = NOW - timedelta(minutes=5)

def good():
    return {"updated_at": NOW.isoformat(), "assets": {"BTCUSD": {
        "source":"Bitget BTCUSDT USDT-FUTURES perpetual (trade candles)", "data_mode":"LIVE_API",
        "closed_at":T.isoformat(), "stale":False, "price":49500.0,
        "v6_plan":{"version":"6.1","status":"WATCH",
                   "early_reversal":{"M15":"WAIT","M30":"WAIT"}}}}}

def test_hourly_report_includes_three_engines_and_wait():
    s=good()
    before=deepcopy(s)
    report=build_report({},s,NOW)
    assert "ICT MASTER" in report and "QUANT 6.0" in report and "QUANT 6.1 · BTCUSDT" in report
    assert "49,500.00" not in report and "M15 27/12 08:15" in report
    assert report.count("Entry: —")==3 and report.count("TP1/2: — / —")==3
    assert "thực thi WAIT" in report and s==before

def test_missing_volume_blocks_signal_label():
    s=good()
    p=s["assets"]["BTCUSD"]["v6_plan"]
    p.update(status="SIGNAL_BUY",early_reversal={"M15":"NO_VOLUME_OR_WARMUP","M30":"PUMP_WATCH"})
    report="\n".join(btc_lines(s,NOW))
    assert "Xu hướng: WAIT" in report and "Thiếu volume xác nhận" in report
    assert "BUY (mô phỏng)" not in report

def test_missing_or_stale_or_wrong_source_has_no_price():
    for s in ({},good(),good(),good()):
        d=s.get("assets",{}).get("BTCUSD",{})
        if d:
            d["price"]=12345.67
            d["source"]="Bybit BTCUSDT"
        report="\n".join(btc_lines(s,NOW))
        assert "WAIT" in report and "12,345.67" not in report
    s=good()
    s["assets"]["BTCUSD"]["closed_at"]=(NOW-timedelta(hours=1)).isoformat()
    assert "49,500.00" not in "\n".join(btc_lines(s,NOW))

def test_watch_state_and_existing_tracker_not_new_order():
    s=good()
    d=s["assets"]["BTCUSD"]
    d["v6_plan"]["early_reversal"]["M30"]="MSS_FVG_CONFIRMED"
    d["v6_active"]={"source_basis":"BITGET:USDT-FUTURES:BTCUSDT:TRADES","state":"PENDING","side":"SELL",
                    "entry":49600,"sl":50000,"tp1":49000,"tp2":48600}
    result="\n".join(btc_lines(s,NOW))
    assert "Xu hướng: WATCH" in result and "MSS/FVG · CHỜ RETEST" in result
    assert "SELL CHỜ GIÁ VỀ ENTRY (mô phỏng)" in result and "Entry: 49,600.00" in result and "không phải lệnh broker" in result
    d["v6_active"]["source_basis"]="OLD_FEED"
    assert "Entry: 49,600.00" not in "\n".join(btc_lines(s,NOW))


def test_current_btc_tracker_missing_tp2_stays_missing():
    s=good()
    d=s["assets"]["BTCUSD"]
    d["v6_active"]={"source_basis":"BITGET:USDT-FUTURES:BTCUSDT:TRADES","state":"ACTIVE","side":"SELL",
                    "entry":49600,"sl":50000,"tp1":49000,"tp2":None}
    result="\n".join(btc_lines(s,NOW))
    assert "ĐÃ CHẠM ENTRY (mô phỏng)" in result
    assert "TP1/2: 49,000.00 / —" in result
    assert "không phải lệnh broker" in result
