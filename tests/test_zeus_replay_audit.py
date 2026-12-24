import json
import zipfile
import pandas as pd
from zeus_replay_audit import capture_frame,collect

def test_replay_capture_collect(tmp_path):
    df=pd.DataFrame({'open':[1.,2.],'high':[2.,3.],'low':[1.,2.],'close':[2.,3.],'volume':[None,8.]},index=pd.to_datetime(['2026-12-24T06:00Z','2026-12-24T06:15Z']))
    d={'source':'Twelve Data XAU/USD','closed_at':'2026-12-24T06:15:00+00:00','data_mode':'ALTERNATE','action_gate':'WAIT','v6_plan':{'status':'SIGNAL_BUY','setup_candidate':{'id':'s1','entry':2}},'v6_events':[{'event_id':'s1:new','kind':'NEW_SETUP'}]}
    capture_frame(df,d,'XAUUSD',tmp_path,captured_at='2026-12-24T06:18:00Z',run_id='123',sha='abcdef')
    state={'updated_at':'2026-12-24T06:18:00Z','assets':{'XAUUSD':d}}
    q=tmp_path/'quant-run-123.zip'
    with zipfile.ZipFile(q,'w') as z:
        z.writestr('zeus_radar_state.json',json.dumps(state))
        for n in ('XAUUSD_input.json','XAUUSD_input.csv'):
            z.write(tmp_path/n,n)
    assert collect([q,q],'2026-12-24',tmp_path)=={'runs':1,'decisions':1,'events':1,'input_rows':2}
    assert 'SIGNAL_BUY' in (tmp_path/'QUANT_DECISIONS_2026-12-24.csv').read_text()
    assert 'WAIT' in (tmp_path/'QUANT_DECISIONS_2026-12-24.csv').read_text()
    assert collect([q],'2026-12-23',tmp_path)['runs']==0

def test_replay_broken_hash_fail_closed(tmp_path):
    d={'source':'Twelve Data XAU/USD','closed_at':'2026-12-24T06:15:00+00:00','action_gate':'WAIT'}
    q=tmp_path/'quant-run-124.zip'
    with zipfile.ZipFile(q,'w') as z:
        z.writestr('zeus_radar_state.json',json.dumps({'updated_at':'2026-12-24T06:18:00Z','assets':{'XAUUSD':d}}))
        z.writestr('XAUUSD_input.csv','timestamp,open,high,low,close\n2026-12-24T06:15:00Z,1,2,1,2\n')
        z.writestr('XAUUSD_input.json',json.dumps({'symbol':'XAUUSD','source':d['source'],'run_id':'124','closed_at':d['closed_at'],'timestamp_kind':'close','sha256':'BAD'}))
    out=collect([q],'2026-12-24',tmp_path)
    assert out['input_rows']==0
    assert 'INVALID_CAPTURE_NOT_USED' in (tmp_path/'QUANT_DAILY_2026-12-24.csv').read_text()
