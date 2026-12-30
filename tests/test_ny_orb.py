from datetime import datetime,timezone,timedelta
import pandas as pd
import numpy as np
from zeus_ny_orb import *
from zeus_notify import make_plan

def frame():
    t=pd.date_range("2026-07-01","2026-10-15",freq="h",tz="UTC")
    t=[x for x in t if all(research_bar_allowed("XAUUSD",(x.to_pydatetime()+timedelta(minutes=m))) for m in (15,30,45,60))]
    x=3000+np.arange(len(t))*2
    return pd.DataFrame(dict(open=x,high=x+6,low=x-2,close=x+5),index=t)

def test_fixed_utc_not_dst_and_holiday():
    for day in ("2026-07-06","2026-12-14","2027-01-04"):
        t=pd.Timestamp(day+" 14:30",tz="UTC")
        assert signal_slot(t).hour==13
        assert signal_slot(t).tz_convert("Asia/Ho_Chi_Minh").hour==20
    for day in ("2026-07-08","2026-12-21","2027-01-01","2027-01-02","2026-07-05"):
        assert signal_slot(pd.Timestamp(day+" 14:30",tz="UTC")) is None

def test_closed_features_and_gate():
    f=frame(); stamp=pd.Timestamp("2026-10-13 13:00",tz="UTC")
    assert warmup_ok(f,stamp)
    feat=add_features(f)
    early=add_features(f.loc[:stamp])
    assert early.loc[stamp,"d_ema50"]==feat.loc[stamp,"d_ema50"]
    assert early.loc[stamp,"or_high"]==feat.loc[stamp,"or_high"]
    c=candidate(feat,stamp);assert c["side"]=="BUY"
    assert enter(c,c["sl"]+.1) is None
    ticket=enter(c,c["sl"]+3)
    assert ticket["tp1"]==ticket["entry"]+ticket["risk"]
    assert ticket["tp2"]==ticket["entry"]+2.5*ticket["risk"]
    missing=f.drop(f.index[-1])
    # Missing future data does not affect an earlier signal.
    assert warmup_ok(missing,stamp)

def test_sl_before_tp_and_partial_be():
    for side in ("BUY","SELL"):
        sign=1 if side=="BUY" else -1
        t=enter(dict(side=side,sl=100-sign*5),100)
        both=pd.Series(dict(high=max(t["sl"],t["tp2"])+1,low=min(t["sl"],t["tp2"])-1,close=100))
        assert advance(t,both,pd.Timestamp("2027-01-04 15:00",tz="UTC"))==["SL"]
        assert t["pnl_r"]==-1-t["cost_ratio"]
        t=enter(dict(side=side,sl=100-sign*5),100)
        b=pd.Series(dict(high=t["tp1"] if sign==1 else t["entry"],low=t["entry"] if sign==1 else t["tp1"],close=100))
        assert advance(t,b,pd.Timestamp("2027-01-04 15:00",tz="UTC"))==["TP1"]
        assert t["cur_sl"]==t["be"]
        assert advance(t,both,pd.Timestamp("2027-01-04 16:00",tz="UTC"))==["TP1_BE"]
        assert abs(t["pnl_r"]-(.62-t["cost_ratio"]))<1e-9

def test_time_exit_and_no_v3_early_be():
    t=enter(dict(side="BUY",sl=95),100)
    bar=pd.Series(dict(high=t["entry"]+.8*t["risk"],low=t["entry"]-.1*t["risk"],close=t["entry"]))
    start=pd.Timestamp("2027-01-04 15:00",tz="UTC")
    for j in range(23):
        assert advance(t,bar,start+pd.Timedelta(hours=j))==[] and t["cur_sl"]==95
    assert advance(t,bar,start+pd.Timedelta(hours=23))==["TIME"]
    assert t["pnl_r"]==-t["cost_ratio"]

def to_m15(f):
    arr=[]
    for stamp,b in f.iterrows():
        for j in range(1,5):
            arr.append({"stamp":stamp.to_pydatetime()+timedelta(minutes=j*15),**b.to_dict()})
    return pd.DataFrame(arr).set_index("stamp")

def test_process_same_slot_once_and_no_overlap():
    h=frame();stamp=pd.Timestamp("2026-10-13 13:00",tz="UTC")
    m=to_m15(h)
    t=stamp+pd.Timedelta(hours=1,minutes=31)
    m=m.loc[m.index<=t]
    calls=[]
    def fetch():
        calls.append(1);return h.loc[:stamp]
    s,status,ev=process({"version":VERSION},m,t,fetch)
    assert active(s) and ev[0]["kind"]=="NEW_SETUP" and len(calls)==1
    ss,status,ev2=process(s,m,t,fetch)
    assert ss==s and ev2==[] and len(calls)==1
    ss,status,ev2=process({"version":VERSION},m,t,fetch,allow_new=False)
    assert not active(ss) and ev2==[] and len(calls)==1

def test_notify_model_name_dedupe_and_source_lock():
    t=pd.Timestamp("2027-01-04 14:31",tz="UTC")
    p=enter(dict(id=VERSION+":x",model=VERSION,source_basis=BASIS,side="BUY",sl=95),100)
    ev={"event_id":p["id"]+":NEW_SETUP","kind":"NEW_SETUP","ticket":p,"closed_at":(t-pd.Timedelta(minutes=1)).isoformat()}
    asset=dict(data_mode="ALTERNATE",source="Twelve Data XAU/USD",closed_at=ev["closed_at"],stale=False,ny_orb=dict(version=VERSION,events=[ev]))
    out,res=make_plan({"assets":{"XAUUSD":asset}},{},t.to_pydatetime(),allow_daily=False)
    assert len(out)==1 and "NY ORB V2" in out[0]["caption"] and "không xác nhận khớp broker" in out[0]["caption"]
    assert make_plan({"assets":{"XAUUSD":asset}},res,t.to_pydatetime(),allow_daily=False)[0]==[]
    asset["source"]="Twelve Data NDX"
    assert make_plan({"assets":{"XAUUSD":asset}},{},t.to_pydatetime(),allow_daily=False)[0]==[]

def test_engine_orb_state_init_and_missing_fail_closed(tmp_path,monkeypatch):
    import zeus_quant_engine as z
    monkeypatch.setattr(z,"DATA",tmp_path)
    monkeypatch.setenv("ZEUS_ORB_INIT","1")
    h=frame()
    f=to_m15(h).tail(640)
    d={}
    # January4 missing state cannot be recreated even with init flag.
    assert z._orb_attach(d,f,pd.Timestamp("2027-01-04 08:00",tz="UTC"),allow_new=True,fetch_h1=lambda:None)
    assert d["ny_orb"]["status"]=="WAIT_STATE_UNVERIFIED" and not (tmp_path/STATE).exists()
    # Initialization strictly during known holiday (after cutover verification).
    assert not z._orb_attach(d,f,pd.Timestamp("2026-12-30 08:00",tz="UTC"),allow_new=True,fetch_h1=lambda:None)
    assert (tmp_path/STATE).exists()
    (tmp_path/STATE).write_text('{}')
    assert z._orb_attach(d,f,pd.Timestamp("2026-12-30 08:00",tz="UTC"),allow_new=True,fetch_h1=lambda:None)
    assert (tmp_path/STATE).read_text()=='{}'

def test_duplicate_failed_h1_attempt_not_refetched():
    h=frame();stamp=pd.Timestamp("2026-10-13 13:00",tz="UTC");t=stamp+pd.Timedelta(hours=1,minutes=31)
    m=to_m15(h);m=m.loc[m.index<=t]
    attempts=[]
    def bad():
        attempts.append(1);raise ValueError
    s,status,events=process({"version":VERSION},m,t,bad)
    assert status=="WAIT_H1_UNAVAILABLE" and not events
    s,status,events=process(s,m,t,bad)
    assert len(attempts)==1
