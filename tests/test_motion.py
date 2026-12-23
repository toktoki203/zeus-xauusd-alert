import unittest
import numpy as np
import pandas as pd
from zeus_motion import motion
from zeus_quant_engine import simulate

class MotionTests(unittest.TestCase):
    def test_shared_mc(self):
        display={}
        kwargs=dict(h=4,n=1000,ns=500)
        result=simulate(3500,.1,5,display=display,**kwargs)
        self.assertEqual(result,simulate(3500,.1,5,**kwargs))
        for label,values in zip(('base','stress'),result):
            row=display[label]['fan'][-1]
            self.assertEqual([round(row[k],4) for k in ('q10','q50','q90')],values)
            h=display[label]['density']
            self.assertAlmostEqual(sum(h['mass'])+h['outside'],1)
    def test_motion(self):
        idx=pd.date_range('2026-01-01',periods=220,freq='15min',tz='UTC')
        y=np.arange(220)+100+np.sin(np.arange(220))
        f=pd.DataFrame(dict(open=y,close=y,high=y+1,low=y-1),index=idx)
        a=motion(f)['bars']
        self.assertEqual(len(a),192)
        self.assertEqual(a[-2],motion(f.iloc[:-1])['bars'][-1])
        self.assertTrue(0<=a[-1]['k']<=1)
        self.assertIsNone(motion(f.drop(idx[-4]))['bars'][-1]['k'])
        self.assertIsNone(motion(f*0+1)['bars'][-1]['z'])
