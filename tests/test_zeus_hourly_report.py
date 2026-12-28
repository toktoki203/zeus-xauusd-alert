import datetime as dt
import hashlib
import hmac
from zeus_hourly_report import build_report, ict_load, UTC

NOW = dt.datetime(2026,12,24,4,50,tzinfo=UTC)
def ms(t): return int(t.timestamp()*1000)
CLOSED=NOW-dt.timedelta(minutes=5)
ICT={"source":"TWELVE_DATA_XAU_USD","generated_ms":ms(NOW),"closed_ms":ms(CLOSED),
     "scan_slot_ms":ms(CLOSED),"price":3638.30,"decision":"WAIT_NO_VSA","htf":"SHORT"}
Q={"updated_at":NOW.isoformat(),"assets":{"XAUUSD":{"source":"Twelve Data XAU/USD",
     "closed_at":CLOSED.isoformat(),"price":3638.30,"action_gate":"PASS_LONG",
     "execution_gate":"PASS_LONG","execution_source_verified":False,"stale":False,
     "v6_plan":{"setup_candidate":{"mc_ev_eff_r":0.089,"entry":3631.09}}}}}

def test_combined_wait_with_alternate_feed():
    r=build_report(ICT,Q,NOW)
    assert "ICT MASTER · XAU/USD" in r and "QUANT 6.0 · XAU/USD" in r
    assert r.count("Xu hướng:") == 3
    assert "Thiếu volume" in r and "+0.089R" not in r and "cùng nến" in r
    assert "3631.09" not in r and r.count("Entry: —")==3

def test_market_no_feed_and_old_candles():
    assert build_report({}, {}, NOW).count("Dữ liệu thiếu hoặc cũ")==2
    assert build_report(ICT,Q,NOW+dt.timedelta(hours=2)).count("Dữ liệu thiếu hoặc cũ")==2

def test_missing_ict_slot_and_future_candle():
    assert "Lý do vào lệnh: Dữ liệu thiếu hoặc cũ" in build_report({**ICT,"scan_slot_ms":0},Q,NOW)
    assert "Lý do vào lệnh: Dữ liệu thiếu hoặc cũ" in build_report({**ICT,"closed_ms":ms(NOW+dt.timedelta(seconds=1))},Q,NOW)

def test_ict_signature_does_not_transmit_token(monkeypatch):
    import zeus_hourly_report as m
    def mock(url,body):
        assert "secret" not in body and "token" not in body
        expected=hmac.new(b"test-only",f"ZEUS_ICT_STATUS_V1|{body['sent_ms']}|{body['nonce']}".encode(),hashlib.sha256).hexdigest()
        assert body["signature"]==expected
        return {"status":"ok","schema":"zeus-ict-hourly-v1"}
    monkeypatch.setattr(m,"post",mock)
    assert ict_load("https://example.invalid","test-only")["status"]=="ok"
