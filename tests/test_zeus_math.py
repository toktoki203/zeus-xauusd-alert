from datetime import timedelta
import unittest,sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from unittest.mock import patch
import pandas as pd
import numpy as np
import zeus_quant_engine as z

def sample():
    t=pd.date_range("2026-11-02T04:15:00Z",periods=640,freq="15min")
    c=3600+np.cumsum(np.random.default_rng(43).normal(.03,1.5,len(t)))
    o=np.r_[3600,c[:-1]]
    return pd.DataFrame(dict(open=o,high=np.maximum(o,c)+.3,low=np.minimum(o,c)-.4,close=c),index=t)

class MathTests(unittest.TestCase):
    def test_wkb(self):
        self.assertAlmostEqual(z.wkb_reject(0),.5)
        self.assertGreaterEqual(z.wkb_reject(1.10),.90)
    def test_prefix(self):
        f=sample(); cutoff=f.index[-25]
        a=z.diagnostics(f.loc[:cutoff],"BTCUSD")
        g=f.copy();g.loc[g.index>cutoff]*=2
        self.assertEqual(a,z.diagnostics(g.loc[:cutoff],"BTCUSD"))
    def test_w2(self):
        r=np.r_[np.random.default_rng(4).normal(0,.001,120),.3]
        self.assertGreater(z.w2_pulse(r),2)
    def test_gate(self):
        d=dict(side="LONG",regime="SCATTERING_BULL",execution_source_verified=True,stale=False,
               r_k=1.25,wkb_reject_pct=90,rr_net=3.,ev_eff=.25,stress_lcb=.01,stress_oos_validated=True,
               v43_guard="CLEAR",gamma_wall_guard="CLEAR")
        self.assertEqual(z.execution_gate(d),"PASS_LONG")
        for key,val in dict(ev_eff=-.01,rr_net=2.99,stress_lcb=0,stress_oos_validated=False,stale=True,
                            gamma_wall_guard="UNVERIFIED",wkb_reject_pct=89,execution_source_verified=False).items():
            self.assertEqual(z.execution_gate(dict(d,**{key:val})),"WAIT")
        self.assertEqual(z.execution_gate({}),"WAIT")
    def test_missing_feed(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            with patch.multiple(z,DATA=p,OUT=p,STATE_FILE=p/"state.json",AUDIT=p/"audit.jsonl"):
                snap=z.run_cycle(offline=True)
                self.assertTrue(all(x["action_gate"]=="WAIT" and x["entry"] is None for x in snap["assets"].values()))
    def test_timestamp(self):
        f=sample(); f.index-=pd.Timedelta(minutes=15)
        v=f.reset_index(names="timestamp").assign(timestamp_kind="open",confirm=1,instrument="BTC-USDT-SWAP",price_basis="trades")
        inc=v.tail(1).assign(timestamp=v.timestamp.iloc[-1]+pd.Timedelta(minutes=15),confirm=0)
        data=pd.concat([v,inc])
        self.assertEqual(z.load_csv(data.to_csv(index=False).encode(),"BTCUSD").index[-1],f.index[-1]+pd.Timedelta(minutes=15))
        for bad in (v.assign(price_basis="mark"),v.assign(instrument="BTC-USDT")):
            with self.assertRaises(ValueError): z.load_csv(bad.to_csv(index=False).encode(),"BTCUSD")
    def test_mc(self):
        a=z.simulate(3600,.1,3,seed=19,n=1500,ns=700)
        self.assertEqual(a,z.simulate(3600,.1,3,seed=19,n=1500,ns=700))
        self.assertTrue(all(q[0]<q[1]<q[2] for q in a))
    def test_complete_h4(self):
        f=sample()
        h=z.aggregate(f,4,2)
        self.assertEqual(h.index[0].hour%4,2)
        self.assertTrue((h.index<=f.index[-1]).all())
    def test_full_scan(self):
        f=sample(); d=z.scan_one("BTCUSD",f,f.index[-1].to_pydatetime())
        self.assertEqual(d["execution_gate"],"WAIT")
        self.assertIsNone(d["entry"])
        self.assertEqual((d["n_mc"],d["n_stress"]),(60000,30000))
        self.assertIsNone(d["p_win_pct"])

class AMDTests(unittest.TestCase):
    def test_amd_causal_and_png(self):
        from zeus_amd_snapshot import amd_levels,render_snapshot
        from struct import unpack
        f=sample()
        # 06:00–14:00 VN, data includes complete Asia session, no future bars.
        end=pd.Timestamp("2026-11-05T07:00:00Z")
        g=f.loc[:end]
        a=amd_levels(g)
        self.assertTrue(a["asia_complete"])
        self.assertFalse(a["swept_bsl"])
        self.assertFalse(a["swept_ssl"])
        self.assertIsNone(a["reversal_level"])
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"x.png"
            render_snapshot(g,dict(a,symbol="SYNTHETIC",action_gate="WAIT"),p)
            self.assertEqual(unpack(">II",p.read_bytes()[16:24]),(1200,680))
    def test_notify_dedup(self):
        from zeus_notify import make_plan
        t=pd.Timestamp("2026-12-23T07:30Z").to_pydatetime()
        s={"assets":{"XAUUSD":{"action_gate":"WAIT","reason":"fixture"}}}
        a,r=make_plan(s,{},t)
        self.assertEqual(len(a),1)
        self.assertIn("Nguồn sai/thiếu",a[0]["caption"])
        self.assertEqual(make_plan(s,r,t)[0],[])

class ExecutionMathTests(unittest.TestCase):
    def test_fill_sl_tp_timeout(self):
        from zeus_execution_math import score_paths
        p=np.array([[101,100,103],[101,100,99],[101,98,104],[101,100,100.5],[101,102,104]])
        a=score_paths(p,"LONG",100,99,103,.1,1)
        self.assertEqual(a["fill_pct"],60)
        self.assertAlmostEqual(a["ev_eff"],(.0+2.9/1.1-1+.4/1.1)/5)
        self.assertFalse(a["calibrated"])
        self.assertAlmostEqual(a["p_tp_pct"],100/3)

class AdvancedDiagnosticsTests(unittest.TestCase):
    def test_no_fake_volume_and_prefix(self):
        import json
        from zeus_diagnostics import build_diagnostics
        f=sample();a=build_diagnostics(f)
        self.assertIsNone(a["liquidity_map"]["vpoc"])
        self.assertIsNotNone(a["liquidity_map"]["tpo_poc"])
        self.assertEqual(len(a["liquidity_map"]["bins"]),24)
        self.assertEqual(len(a["candle_3d"]["trajectory_24"]),24)
        self.assertIsNotNone(a["vol_surface"]["rv_72h_pct"])
        self.assertIsNone(build_diagnostics(f.drop(f.index[-200:-100]))["vol_surface"]["rv_72h_pct"])
        p=build_diagnostics(f.iloc[:-3])["candle_3d"]["current"].copy()
        last=a["candle_3d"]["trajectory_24"][-4].copy()
        p.pop("bar_offset");last.pop("bar_offset");self.assertEqual(p,last)
        v=build_diagnostics(f.assign(volume=100.))
        self.assertIsNotNone(v["liquidity_map"]["vpoc"])
        self.assertEqual(v["candle_3d"]["current"]["energy_source"],"RANGE_X_SQRT_FEED_VOLUME_RATIO")
        json.dumps(a,allow_nan=False)
    def test_ten_closed_days(self):
        from zeus_amd_plan import daily_buckets
        f=sample(); ix=pd.date_range("2026-11-01T00:15Z",periods=96*12+2,freq="15min")
        x=pd.DataFrame({"open":100.,"high":101.,"low":99.,"close":100.},index=ix)
        b=daily_buckets(x,"BTCUSD")
        self.assertEqual(len(b),12)
        self.assertEqual(b[-1]["date"],"2026-11-12")
        self.assertEqual(len(daily_buckets(x.drop(ix[100]),"BTCUSD")),11)
    def test_options_metadata_and_csv_volume(self):
        from zeus_options import load_surface
        import tempfile
        f=sample().assign(volume=np.nan)
        v=z.validate(f);self.assertTrue(v.volume.isna().all())
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"opts.json";t=pd.Timestamp("2026-11-23T00:00Z")
            p.write_text('{"BTCUSD":{"instrument":"BTC-USDT-SWAP","source":"manual","as_of":"2026-11-23T00:00:00Z","sabr_alpha":0.1,"sabr_rho":0,"sabr_nu":0.2,"sabr_beta":0.5}}')
            self.assertEqual(load_surface(p,"BTCUSD","BTC-USDT-SWAP",t)["options_surface_status"],"DECLARED_PARAMS_NOT_INDEPENDENTLY_VERIFIED")
            self.assertEqual(load_surface(p,"BTCUSD","BTC/USD",t)["options_surface_status"],"AWAITING_MATCHED_OPTIONS_CHAIN")

    def test_advanced_full_pipeline_replay(self):
        from datetime import timezone
        import tempfile
        ix=pd.date_range("2026-11-01T00:15Z",periods=96*12+48,freq="15min")
        rng=np.random.default_rng(7);c=3600+np.cumsum(rng.normal(0,1,len(ix)));o=np.r_[3600,c[:-1]]
        f=pd.DataFrame(dict(timestamp=ix,open=o,high=np.maximum(o,c)+.5,low=np.minimum(o,c)-.5,close=c))
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            with patch.multiple(z,DATA=p,OUT=p,STATE_FILE=p/"state.json",AUDIT=p/"audit.jsonl"),patch.object(z,"now",return_value=ix[-1].to_pydatetime()),patch.object(z,"simulate",return_value=((1.,2.,3.),(1.,2.,3.))):
                a=z.run_cycle(offline=True,uploads={"BTCUSD":f.to_csv(index=False).encode()})["assets"]["BTCUSD"]
                self.assertEqual(a["action_gate"],"WAIT")
                self.assertEqual(a["amd_plan"]["htf_days_available"],10)
                self.assertEqual(a["candle_3d"]["x_reference"],"PRIOR_CONFIRMED_HTF_RANGE")
                self.assertIsNone(a["liquidity_map"]["vpoc"])
                self.assertIsNone(a["entry"])
                self.assertTrue(a["rule_matrix"])

class TelegramMigrationTests(unittest.TestCase):
    def test_bootstrap_only_once_and_alternate_is_not_signal(self):
        from zeus_notify import make_plan
        t=pd.Timestamp("2026-12-23T05:30Z").to_pydatetime()
        s={"assets":{"XAUUSD":{"action_gate":"WAIT","source":"Twelve Data XAU/USD","data_mode":"ALTERNATE","stale":False,"closed_at":"2026-12-23T05:30Z","snapshot_image":"snapshots/XAUUSD_amd_latest.png"},"BTCUSD":{"action_gate":"PRE_EXPANSION","source":"spot","data_mode":"ALTERNATE","stale":False,"closed_at":"2026-12-23T05:30Z"}}}
        a,r=make_plan(s,{},t,True)
        self.assertEqual(a,[])  # No autonomous bootstrap/WAIT spam.
        self.assertEqual(make_plan(s,r,t,True)[0],[])
    def test_live_pre_expansion_cooldown_and_no_pass(self):
        from zeus_notify import make_plan
        t=pd.Timestamp("2026-12-23T05:30Z").to_pydatetime()
        d=dict(action_gate="PRE_EXPANSION",data_mode="LIVE_API",stale=False,closed_at=t.isoformat())
        s={"assets":{"BTCUSD":d}}
        a,r=make_plan(s,{},t);self.assertEqual(a,[])  # PRE_EXPANSION is a watch, not an event.
        later=t+timedelta(minutes=30);d["closed_at"]=later.isoformat()
        self.assertEqual(make_plan(s,r,later)[0],[])
        later=t+timedelta(hours=1);d["closed_at"]=later.isoformat()
        self.assertEqual(make_plan(s,r,later)[0],[])
        d["action_gate"]="PASS_LONG";self.assertEqual(make_plan(s,r,later)[0],[])
    def test_mock_api_confirmation(self):
        from zeus_notify import send_plan
        from unittest.mock import Mock
        response=Mock(status_code=200);response.json.return_value={"ok":True,"result":{"message_id":123}}
        with patch("zeus_notify.requests.post",return_value=response) as post:
            send_plan([{"caption":"fixture","image":None}],"TEST_TOKEN","TEST_CHAT")
            self.assertEqual(post.call_count,1)
        response.json.return_value={"ok":True,"result":{}}
        with patch("zeus_notify.requests.post",return_value=response) as post:
            with self.assertRaises(SystemExit):send_plan([{"caption":"fixture","image":None}],"TEST_TOKEN","TEST_CHAT")
            self.assertEqual(post.call_count,1)


class SessionDeliveryTests(unittest.TestCase):
    def test_session_windows(self):
        from zeus_notify import pre_session
        for day,eu,us in [('2026-12-23',7,12),('2026-07-08',6,11),('2026-03-18',7,11)]:
            for hour,slot in [(eu,'EU'),(us,'US')]:
                t=pd.Timestamp(f'{day}T{hour:02d}:30Z').to_pydatetime()
                self.assertEqual(pre_session(t)[0],slot)
                self.assertEqual(pre_session(t+timedelta(minutes=29))[0],slot)
                self.assertIsNone(pre_session(t+timedelta(minutes=30)))
                self.assertIsNone(pre_session(t-timedelta(seconds=1)))
        self.assertIsNone(pre_session(pd.Timestamp('2026-12-26T07:30Z').to_pydatetime()))

    def test_send_deadline(self):
        from zeus_notify import send_plan
        with patch("zeus_notify.requests.post") as post:
            send_plan([dict(deadline="2001-01-01T00:00:00+00:00",caption='expired')],'dummy','chat')
            post.assert_not_called()

    def test_preopen_priority(self):
        from zeus_notify import make_plan
        t=pd.Timestamp('2026-12-23T12:31Z').to_pydatetime()
        d=dict(action_gate="PRE_EXPANSION",data_mode="LIVE_API",stale=False,closed_at=t.isoformat())
        s={"assets":{"BTCUSD":d}}
        a,r=make_plan(s,{},t,True)
        self.assertEqual(len(a),1)
        self.assertIn('Đầu phiên Mỹ',a[0]['caption'])
        self.assertEqual(make_plan(s,r,t+timedelta(minutes=10))[0],[])

class DailyAMDDeliveryTests(unittest.TestCase):
    def gold(self,t):
        return dict(action_gate="WAIT",source="Twelve Data XAU/USD",data_mode="ALTERNATE",
            stale=False,closed_at=t.isoformat(),timestamp_vn="23/12/2026 13:30",
            snapshot_image="snapshots/XAUUSD_amd_latest.png",amd_plan=dict(
            daily_open=3600.,asia_low=3580.,asia_high=3610.,asia_eq=3595.,asia_complete=False,
            pdh=3630.,pdl=3567.,amd_phase="A",bias="BEARISH_CONTEXT",reversal_pivot=3599.))
    def test_daily_image_once_and_next_day(self):
        from zeus_notify import make_plan
        t=pd.Timestamp("2026-12-23T01:00Z").to_pydatetime()
        d=self.gold(t); snap={"assets":{"XAUUSD":d}}
        self.assertEqual(make_plan(snap,{},t)[0],[])  # Daily AMD is on-demand only.
        t=t.replace(hour=7,minute=30);d["closed_at"]=t.isoformat()
        a,r=make_plan(snap,{},t)
        self.assertEqual(len(a),1);self.assertEqual(a[0]["image"],"snapshots/XAUUSD_amd_latest.png")
        self.assertIn("Đầu phiên Âu",a[0]["caption"])
        self.assertIn("không phải OANDA",a[0]["caption"])
        later=t+timedelta(minutes=30);d["closed_at"]=later.isoformat()
        self.assertEqual(make_plan(snap,r,later)[0],[])
        nextday=t+timedelta(days=1);d["closed_at"]=nextday.isoformat()
        self.assertEqual(len(make_plan(snap,r,nextday)[0]),1)
    def test_no_stale_proxy_or_missing_image(self):
        from zeus_notify import make_plan
        t=pd.Timestamp("2026-12-23T01:00Z").to_pydatetime()
        for changes in ({"stale":True},{"closed_at":(t-timedelta(minutes=21)).isoformat()},
                        {"source":"Yahoo Finance GC=F"},{"snapshot_image":None},{"amd_plan":None}):
            d=dict(self.gold(t),**changes)
            self.assertEqual(make_plan({"assets":{"XAUUSD":d}},{},t)[0],[])
    def test_daily_merges_with_first_session_and_preserves_second_session(self):
        from zeus_notify import make_plan
        t=pd.Timestamp("2026-12-23T07:30Z").to_pydatetime()
        d=self.gold(t);snap={"assets":{"XAUUSD":d}}
        a,r=make_plan(snap,{},t)
        self.assertEqual(len(a),1);self.assertIn("Đầu phiên Âu",a[0]["caption"])
        self.assertNotIn("AMD NGÀY",a[0]["caption"]);self.assertIn("BRIEF_V2:2026-12-23:1430",r)
        later=pd.Timestamp("2026-12-23T12:30Z").to_pydatetime();d["closed_at"]=later.isoformat()
        b,_=make_plan(snap,r,later)
        self.assertEqual(len(b),1);self.assertIn("Đầu phiên Mỹ",b[0]["caption"])
        self.assertNotIn("AMD NGÀY",b[0]["caption"])
    def test_missing_required_png_does_not_fallback_to_text(self):
        from zeus_notify import send_plan
        with tempfile.TemporaryDirectory() as td,patch("zeus_notify.OUT",Path(td)),patch("zeus_notify.requests.post") as post:
            with self.assertRaises(SystemExit):
                send_plan([{"caption":"daily","image":"snapshots/XAUUSD_amd_latest.png","require_image":True}],"TEST","CHAT")
            post.assert_not_called()

    def test_push_does_not_create_extra_daily_event(self):
        from zeus_notify import make_plan
        t=pd.Timestamp("2026-12-23T01:00Z").to_pydatetime()
        snap={"assets":{"XAUUSD":self.gold(t)}}
        self.assertEqual(make_plan(snap,{},t,allow_daily=False)[0],[])

class AMDForwardTests(unittest.TestCase):
    def test_forward_discrete_first_passage_and_png(self):
        import io, struct
        import numpy as np
        from zeus_amd_forward import draw, eligible, forecast, day_timeline
        d={'source':'Twelve Data XAU/USD','symbol':'XAUUSD','data_mode':'ALTERNATE','action_gate':'WAIT',
           'stale':False,'age_minutes':12,'closed_at':'2026-12-23T06:30:00+00:00',
           'price':3591.23797,'mu_1h':-2.2211724481352055,'sigma_1h':6.346206994672016,
           'amd_plan':{'asia_low':3583.20195,'asia_high':3612.26248,'asia_eq':3597.732215,'asia_complete':False}}
        d['motion']={'bars':[{'t':'2026-12-23T06:00:00+00:00','c':3595.0},
            {'t':'2026-12-23T06:30:00+00:00','c':d['price']},{'t':'2026-12-23T06:45:00+00:00','c':9999.0}]}
        timeline=day_timeline(d)
        self.assertEqual(timeline['t0'],13.5)
        self.assertEqual(timeline['actual'][-1,1],d['price'])
        self.assertTrue(np.isnan(timeline['actual'][1,1]))
        self.assertTrue((timeline['actual'][:,0]<=timeline['t0']).all())
        r=forecast(d)
        self.assertEqual(len(r['base']),97)
        np.testing.assert_allclose(r['base_hits'][1],[66.9316666667,31.205,1.8633333333]);np.testing.assert_allclose(r['stress_hits'][1],[62.21,32.6066666667,5.1833333333])
        self.assertTrue(all(abs(sum(h)-100)<1e-8 for h in r['base_hits']))
        self.assertTrue(all(r['base_hits'][i][0]<=r['base_hits'][i+1][0] for i in range(2)))
        out=io.BytesIO();draw(d,out,r);self.assertEqual(struct.unpack('>II',out.getvalue()[16:24]),(1600,1100))
        self.assertFalse(eligible(dict(d,stale=True)));self.assertFalse(eligible(dict(d,source='CSV chưa xác minh')))
        self.assertIsNone(forecast(dict(d,price=d['amd_plan']['asia_low']),n=40,ns=30)['base_hits'][0])
