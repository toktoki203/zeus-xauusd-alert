import json
from zeus_runtime_guard import check_state, check_route


def test_guard_missing_or_malformed_not_flat(tmp_path):
    assert check_state(tmp_path)=={'tracker':'UNVERIFIED','delivery':'UNVERIFIED'}
    (tmp_path/'active_setups.json').write_text('{"XAUUSD": "not a list"}')
    (tmp_path/'telegram_delivery.json').write_text('{"last": "not a timestamp"}')
    assert check_state(tmp_path)=={'tracker':'UNVERIFIED','delivery':'UNVERIFIED'}


def test_guard_supports_legacy_and_empty_verified_state(tmp_path):
    (tmp_path/'active_setups.json').write_text(json.dumps([{'id':'legacy','state':'ACTIVE'}]))
    (tmp_path/'telegram_delivery.json').write_text(json.dumps({'id':'2026-12-30T03:00:00+00:00'}))
    assert check_state(tmp_path)=={'tracker':'PRESENT_VALID','delivery':'PRESENT_VALID'}
    (tmp_path/'active_setups.json').write_text('{}')
    (tmp_path/'telegram_delivery.json').write_text('{}')
    assert check_state(tmp_path)=={'tracker':'PRESENT_VALID','delivery':'PRESENT_VALID'}


def test_private_route_never_sends_and_checks_identity():
    calls=[]
    class Response:
        status_code=200
        def __init__(self,result): self.result=result
        def json(self): return {'ok':True,'result':self.result}
    def post(url,json,timeout):
        method=url.rsplit('/',1)[-1]; calls.append(method)
        return Response({'is_bot':True,'username':'Zeus_Zc_Quant_Bot'}) if method=='getMe' else Response({'id':42,'type':'private'})
    assert check_route('synthetic','42',post)
    assert calls==['getMe','getChat']
    assert not check_route('synthetic','-42',post)
    assert not check_route('synthetic','43',post)
    assert set(calls)=={'getMe','getChat'}
