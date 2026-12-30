import io
import json
from datetime import datetime, timezone
from unittest.mock import Mock
from urllib.error import HTTPError, URLError
import pytest
import zeus_quant_engine as engine
import zeus_feed_preflight as preflight
from zeus_feed_errors import FeedFailure, provider_failure
from zeus_td_budget import TDBudget

T=datetime(2026,12,30,16,1,tzinfo=timezone.utc)


def test_td_permission_has_only_fixed_fields(monkeypatch):
    monkeypatch.setenv("TWELVE_DATA_API_KEY","SECRET")
    response=Mock(status_code=403)
    response.json.return_value={"code":403,"status":"error","message":"SECRET 123.456"}
    monkeypatch.setattr("requests.get",lambda *a,**kw:response)
    with pytest.raises(FeedFailure) as e:engine.get_twelve("USOIL",T)
    assert e.value.diagnostic()=={"failure_reason":"ENTITLEMENT_DENIED","stage":"SERIES","http_status":403,"provider_code":"403"}
    monkeypatch.setattr(preflight,"check_td_budget",lambda:TDBudget(6,"QUOTA_OK"))
    report=preflight.preflight(("USOIL",),clock=lambda:T)
    assert report["results"]["USOIL"]["failure_reason"]=="ENTITLEMENT_DENIED"
    assert "SECRET" not in json.dumps(report) and "123.456" not in json.dumps(report)


def test_unknown_codes_not_echoed_and_403_not_geo():
    e=provider_failure("OKX",stage="LATEST",code="secret123",http_status=403)
    assert e.diagnostic()=={"failure_reason":"ACCESS_FORBIDDEN_UNSPECIFIED","stage":"LATEST","http_status":403}
    assert provider_failure("OKX",stage="HISTORY",code="51001").reason=="INSTRUMENT_NOT_FOUND"


def test_okx_http_error_code_geo_explicit_only(monkeypatch):
    err=HTTPError("https://secret.invalid",403,"raw sensitive",{},io.BytesIO(b'{"code":"50121","msg":"secret IP"}'))
    monkeypatch.setattr(engine,"urlopen",lambda *a,**k:(_ for _ in ()).throw(err))
    with pytest.raises(FeedFailure) as e:engine.get_okx(T)
    assert e.value.diagnostic()=={"failure_reason":"IP_ACCESS_RESTRICTED","stage":"LATEST","http_status":403,"provider_code":"50121"}
    assert "secret" not in str(e.value)


def test_okx_timeout_and_not_enough_history(monkeypatch):
    monkeypatch.setattr(engine,"urlopen",lambda *a,**k:(_ for _ in ()).throw(URLError(TimeoutError("secret"))))
    with pytest.raises(FeedFailure) as e:engine.get_okx(T)
    assert e.value.reason=="NETWORK_TIMEOUT"
    monkeypatch.setattr(engine,"_okx_page",lambda *a,**k:[])
    with pytest.raises(FeedFailure) as e:engine.get_okx(T)
    assert e.value.reason=="INSUFFICIENT_HISTORY"


def test_td_invalid_metadata_and_short_response(monkeypatch):
    monkeypatch.setenv("TWELVE_DATA_API_KEY","SECRET")
    response=Mock(status_code=200)
    monkeypatch.setattr("requests.get",lambda *a,**kw:response)
    response.json.return_value={"meta":{"symbol":"CL=F","interval":"15min"},"values":[]}
    with pytest.raises(FeedFailure) as e:engine.get_twelve("USOIL",T)
    assert e.value.reason=="METADATA_MISMATCH"
    response.json.return_value={"meta":{"symbol":"WTI/USD","interval":"15min"},"values":[]}
    with pytest.raises(FeedFailure) as e:engine.get_twelve("USOIL",T)
    assert e.value.reason=="INSUFFICIENT_HISTORY"
