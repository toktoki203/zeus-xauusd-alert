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
        self.assertIn("ĐỨNG NGOÀI",a[0]["caption"])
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
