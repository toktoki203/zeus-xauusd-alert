"""Integration contracts for staged scope expansion (no network)."""
import csv
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from zeus_replay_audit import capture_frame, collect
from zeus_site_publish import build_body, InvalidBundle


def test_expanded_replay_keeps_fresh_and_market_closed_distinct(tmp_path):
    frame = pd.DataFrame({'open':[1.2], 'high':[1.21], 'low':[1.19], 'close':[1.201], 'volume':[None]},
                         index=pd.to_datetime(['2026-12-30T06:15:00Z']))
    opened = {'source':'Twelve Data EUR/USD', 'data_mode':'ALTERNATE', 'closed_at':'2026-12-30T06:15:00+00:00', 'action_gate':'WAIT'}
    closed = {'source':'Twelve Data NDX', 'data_mode':'MARKET_CLOSED', 'closed_at':None, 'action_gate':'WAIT'}
    capture_frame(frame, opened, 'EURUSD', tmp_path, captured_at='2026-12-30T06:18:00Z',run_id='555',sha='d8f34dc')
    q=tmp_path/'quant-run-555.zip'
    with zipfile.ZipFile(q,'w') as z:
        z.writestr('zeus_radar_state.json', json.dumps({'updated_at':'2026-12-30T06:18:00Z','assets':{'EURUSD':opened,'USTEC':closed}}))
        for f in ('EURUSD_input.csv','EURUSD_input.json'):
            z.write(tmp_path/f,f)
    assert collect([q],'2026-12-30',tmp_path)=={'runs':1,'decisions':2,'events':0,'input_rows':1}
    with (tmp_path/'QUANT_DAILY_2026-12-30.csv').open() as f:
        rows = {row['symbol']:row for row in csv.DictReader(f)}
    assert rows['EURUSD']['input_status']=='VERIFIED_ARTIFACT_HASH'
    assert rows['USTEC']['input_status']=='MARKET_CLOSED_NOT_REQUESTED'
    with (tmp_path/'QUANT_INPUTS_2026-12-30.csv').open() as f:
        assert list(csv.DictReader(f))[0]['volume']==''


def test_legacy_site_projection_does_not_mutate_expanded_state(tmp_path):
    snapshot = {'schema_version':2,'engine_version':'review','updated_at':'2026-12-30T06:18:00Z','amd_phase':'A',
                'assets':{'USTEC':{'action_gate':'WAIT','data_mode':'MARKET_CLOSED'},'BTCUSD':{'action_gate':'WAIT'},
                          'USOIL':{'action_gate':'WAIT'},'EURUSD':{'action_gate':'WAIT'}}}
    state = tmp_path/'zeus_radar_state.json'
    state.write_text(json.dumps(snapshot))
    (tmp_path/'signal_history.jsonl').write_text('\n'.join(json.dumps({'symbol':s,'action_gate':'WAIT'}) for s in snapshot['assets']))
    body=json.loads(build_body(tmp_path,'123','a'*40))
    assert set(body['snapshot']['assets'])=={'BTCUSD','USTEC'}
    assert set(row['symbol'] for row in body['history'])=={'BTCUSD','USTEC'}
    assert json.loads(state.read_text())==snapshot
    snapshot['assets']['UNKNOWN']={'action_gate':'WAIT'}
    state.write_text(json.dumps(snapshot))
    with pytest.raises(InvalidBundle):
        build_body(tmp_path,'123','a'*40)
