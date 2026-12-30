from datetime import datetime, timezone
import json

import pandas as pd

import zeus_feed_preflight as probe
from zeus_td_budget import TDBudget, TDQuotaBlocked

UTC=timezone.utc


def frame(t, *, volume=True):
    f=pd.DataFrame({"open":[1234567.12345],"high":[1234568.12345],
                    "low":[1234566.12345],"close":[1234567.12345]},
                   index=pd.DatetimeIndex([t]))
    if volume:
        f["volume"]=[321.987]
    return f


def test_exact_sources_and_price_free_report(monkeypatch, tmp_path, capsys):
    t=datetime(2026,12,30,16,0,50,tzinfo=UTC)
    c=t.replace(second=0)
    requests=[]
    def okx(t):
        requests.append("BITGET")
        print("raw-price 1234567.12345")
        return frame(c)
    def td(sym,t):
        requests.append(sym)
        return frame(c,volume=False)
    monkeypatch.setattr(probe.engine,"get_bitget",okx)
    monkeypatch.setattr(probe.engine,"get_twelve",td)
    monkeypatch.setattr(probe,"check_td_budget",lambda:TDBudget(6,"QUOTA_OK",probe_attempted=1))
    monkeypatch.setattr(probe.engine,"run_cycle",lambda **kw: (_ for _ in ()).throw(AssertionError("scan not allowed")))
    monkeypatch.chdir(tmp_path)
    report=probe.preflight(clock=lambda:t)
    assert report["preflight"]=="ALL_FEEDS_OK"
    assert requests==["XAUUSD","BITGET","USTEC","USOIL","EURUSD","GBPUSD","USDJPY"]
    assert report["results"]["BTCUSD"]["volume"]=="BITGET_BASE_BTC"
    assert report["results"]["XAUUSD"]["volume"]=="UNAVAILABLE_OR_INCOMPLETE"
    assert report["td_symbol_requests"]==6 and report["td_usage_probes"]==1
    assert "1234567.12345" not in json.dumps(report)
    assert capsys.readouterr().out==""
    assert not list(tmp_path.iterdir())
    assert report["state_written"] is report["telegram_sent"] is report["execution_enabled"] is False


def test_weekend_no_td_or_forex_api(monkeypatch):
    t=datetime(2027,1,2,12,1,tzinfo=UTC)
    monkeypatch.setattr(probe.engine,"get_bitget",lambda t:frame(t.replace(minute=0)))
    def fail(*args):
        raise AssertionError("weekend external noncrypto call")
    monkeypatch.setattr(probe.engine,"get_twelve",fail)
    monkeypatch.setattr(probe,"check_td_budget",fail)
    out=probe.preflight(clock=lambda:t)
    assert out["preflight"]=="PARTIAL"
    assert out["checked"]==["BTCUSD"]
    assert len(out["deferred"])==6
    assert out["td_symbol_requests"]==out["td_usage_probes"]==0


def test_quota_blocks_remainder_and_redacts_exception(monkeypatch):
    t=datetime(2026,12,30,16,0,50,tzinfo=UTC)
    monkeypatch.setattr(probe.engine,"get_bitget",lambda t:(_ for _ in ()).throw(ValueError("sensitive key=ABC")))
    monkeypatch.setattr(probe,"check_td_budget",lambda:TDBudget(6,"QUOTA_OK",probe_attempted=1))
    requests=[]
    def td(sym,t):
        requests.append(sym)
        raise TDQuotaBlocked("private raw payload")
    monkeypatch.setattr(probe.engine,"get_twelve",td)
    out=probe.preflight(clock=lambda:t)
    assert out["preflight"]=="FAILED"
    assert out["td_symbol_requests"]==1
    assert len(out["failed"])==7
    assert requests==["XAUUSD"]
    assert "key=ABC" not in json.dumps(out) and "private raw payload" not in json.dumps(out)


def test_reject_future_stale_and_close_only_mismatch(monkeypatch):
    t=datetime(2026,12,30,21,1,tzinfo=UTC)
    monkeypatch.setattr(probe,"check_td_budget",lambda:TDBudget(6,"QUOTA_OK"))
    monkeypatch.setattr(probe.engine,"get_bitget",lambda t:frame(t+pd.Timedelta(minutes=1)))
    def td(sym,t):
        return frame(t-pd.Timedelta(minutes=25))
    monkeypatch.setattr(probe.engine,"get_twelve",td)
    out=probe.preflight(("BTCUSD","NASDAQ","XAUUSD"),clock=lambda:t)
    assert out["results"]["BTCUSD"]["status"]=="FUTURE_BAR"
    assert out["results"]["USTEC"]["status"]=="FINAL_BAR_UNVERIFIED"
    assert out["results"]["XAUUSD"]["status"]=="STALE"
