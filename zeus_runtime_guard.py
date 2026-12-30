"""Fail-closed check for restored simulated trade/delivery state and private bot route.

No market/order details, secrets, provider bodies or raw exceptions are logged.
Cache prefix restores are valid even with Actions' cache-hit=false. The actual
files must be present and parse as the expected schema; absence is not flat.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from datetime import datetime
import requests

EXPECTED_BOT = 'zeus_zc_quant_bot'


def read_json_strict(path: Path):
    if not path.is_file():
        raise ValueError('state_missing')
    return json.loads(path.read_text(encoding='utf-8'))


def check_state(data_dir: Path) -> dict:
    status = {'tracker':'UNVERIFIED','delivery':'UNVERIFIED'}
    try:
        tracker = read_json_strict(data_dir / 'active_setups.json')
        if isinstance(tracker, list):
            tracker = {'XAUUSD': tracker}
        if not isinstance(tracker, dict) or any(not isinstance(k,str) or not isinstance(v,list) or any(not isinstance(row,dict) for row in v) for k,v in tracker.items()):
            raise ValueError('tracker_schema')
        status['tracker'] = 'PRESENT_VALID'
    except (ValueError,OSError,TypeError):
        pass
    try:
        delivery = read_json_strict(data_dir / 'telegram_delivery.json')
        if not isinstance(delivery,dict):
            raise ValueError('delivery_schema')
        # Existing delivery map is a reservation-key -> ISO timestamp log. A
        # malformed value must not be silently dropped during cutover.
        for k,v in delivery.items():
            if not isinstance(k,str) or not isinstance(v,str) or datetime.fromisoformat(v).tzinfo is None:
                raise ValueError('delivery_schema')
        status['delivery'] = 'PRESENT_VALID'
    except (ValueError,OSError,TypeError):
        pass
    return status


def check_route(token: str, chat: str, post=requests.post) -> bool:
    if not token or not chat or not chat.isdigit() or int(chat)<=0:
        return False
    try:
        def call(method,payload):
            resp=post('https://api.telegram.org/bot'+token+'/'+method,json=payload,timeout=12)
            data=resp.json()
            if resp.status_code!=200 or data.get('ok') is not True or not isinstance(data.get('result'),dict):
                raise ValueError('route_unverified')
            return data['result']
        bot=call('getMe',{})
        if str(bot.get('username','')).lower()!=EXPECTED_BOT or bot.get('is_bot') is not True:
            return False
        target=call('getChat',{'chat_id':chat})
        return target.get('type')=='private' and str(target.get('id'))==chat
    except Exception:
        return False


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--route',action='store_true')
    p.add_argument('--data-dir',type=Path,default=Path('data'))
    args=p.parse_args()
    state=check_state(args.data_dir)
    if args.route:
        state['route']='VERIFIED_PRIVATE' if check_route(os.environ.get('TELEGRAM_BOT_TOKEN',''),os.environ.get('TELEGRAM_CHAT_ID','')) else 'UNVERIFIED'
    print(json.dumps(state,sort_keys=True))
    return 0 if all(v in ('PRESENT_VALID','VERIFIED_PRIVATE') for v in state.values()) else 2

if __name__=='__main__': raise SystemExit(main())
