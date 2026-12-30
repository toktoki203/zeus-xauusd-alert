import datetime as dt
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from zeus_hourly_report import btc_photo, deliver_hourly
from zeus_v61_snapshot import plan_levels, render_crypto_snapshot

NOW=dt.datetime(2026,12,27,1,20,tzinfo=dt.timezone.utc)
PNG=bytes([137,80,78,71,13,10,26,10])

def snapshot():
    return {"updated_at":NOW.isoformat(),"assets":{"BTCUSD":{
        "source":"Bitget BTCUSDT USDT-FUTURES perpetual (trade candles)","data_mode":"LIVE_API",
        "stale":False,"closed_at":(NOW-dt.timedelta(minutes=5)).isoformat(),
        "price":49000,"snapshot_timeframe":"M30","snapshot_image":"snapshots/BTCUSD_amd_latest.png",
        "early_reversal":{"M15":{"status":"NO_VOLUME_OR_WARMUP"},"M30":{"status":"NO_VOLUME_OR_WARMUP"}},
        "v6_plan":{"version":"6.1","status":"FILTERED_WAIT","watch_buy_above":49100,"watch_sell_below":48900},
        "liquidity_map":{"source_type":"STRUCTURAL_OHLC_POOL","is_l2":False,"nearest_bsl_pool":49500,"nearest_ssl_pool":48300}
    }}}

def test_fresh_png_required(tmp_path):
    s=snapshot()
    dest=tmp_path/"snapshots/BTCUSD_amd_latest.png"
    dest.parent.mkdir()
    dest.write_bytes(PNG)
    assert btc_photo(s,NOW,tmp_path)==dest
    d=s["assets"]["BTCUSD"]
    d["stale"]=True
    assert btc_photo(s,NOW,tmp_path) is None
    d["stale"]=False
    dest.write_bytes(b"not image")
    assert btc_photo(s,NOW,tmp_path) is None
    dest.write_bytes(PNG)
    d["snapshot_image"]="snapshots/OLD.png"
    assert btc_photo(s,NOW,tmp_path) is None

def test_captioned_photo_and_linked_long_report(capsys):
    res={"chat":{"id":123},"from":{"id":1},"message_id":42}
    bot={"id":1}
    img=Path("test.png")
    with patch("zeus_hourly_report.telegram_photo",return_value=res) as photo, patch("zeus_hourly_report.telegram_call",return_value=res) as message:
        deliver_hourly("token","123",bot,"combined report",img)
        photo.assert_called_once_with("token","123",img,"combined report")
        message.assert_not_called()
        assert "ZEUS_V61_HOURLY_PHOTO_ACK message_id=42" in capsys.readouterr().out
    with patch("zeus_hourly_report.telegram_photo",return_value=res) as photo, patch("zeus_hourly_report.telegram_call",return_value=res) as message:
        deliver_hourly("token","123",bot,"a"*1025,img)
        message.assert_called_once()
        assert photo.call_args.kwargs["reply_id"]==42
    with patch("zeus_hourly_report.telegram_photo",return_value=res) as photo, patch("zeus_hourly_report.telegram_call",return_value=res) as message:
        deliver_hourly("token","123",bot,"combined report",None)
        message.assert_called_once()
        photo.assert_not_called()

def test_plan_render_no_volume_is_watch_not_entry(tmp_path):
    d=snapshot()["assets"]["BTCUSD"]
    levels=plan_levels(d)
    assert [x[0] for x in levels]==["WATCH > ","WATCH < ","BSL proxy","SSL proxy"]
    d["v6_active"]={"source_basis":"OLD_FEED","state":"PENDING","entry":49010}
    assert all(x[0]!="ENTRY" for x in plan_levels(d))
    times=pd.date_range("2026-12-26T01:15Z", periods=96, freq="15min")
    c=np.linspace(48800,49000,len(times))
    f=pd.DataFrame({"open":c-10,"high":c+20,"low":c-20,"close":c,"volume":np.nan},index=times)
    path=tmp_path/"demo.png"
    render_crypto_snapshot(f,d,path)
    assert path.read_bytes().startswith(PNG) and path.stat().st_size > 10000

def test_current_tracker_levels_only():
    d=snapshot()["assets"]["BTCUSD"]
    d["v6_active"]={"source_basis":"BITGET:USDT-FUTURES:BTCUSDT:TRADES","state":"PENDING","side":"SELL","entry":49100,"sl":49500,"tp1":48500,"tp2":48000}
    assert [x[0] for x in plan_levels(d)][:4]==["ENTRY","SL","TP1","TP2"]
