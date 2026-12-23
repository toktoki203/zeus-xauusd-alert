"""Research-only barrier/EV scorer, independent of provider, costs and calibration.
Arrays contain discrete sampled trade-price paths; not broker fills.
"""
import math
import numpy as np

def score_paths(paths, side, entry, sl, tp, roundtrip_cost, ttl_steps):
    a=np.asarray(paths,dtype=float)
    if a.ndim!=2 or len(a)==0 or a.shape[1]<2 or not np.isfinite(a).all(): raise ValueError("invalid path array")
    if side not in ("LONG","SHORT") or not all(math.isfinite(x) for x in (entry,sl,tp,roundtrip_cost)) or roundtrip_cost<0:
        raise ValueError("invalid cost/side")
    sign=1 if side=="LONG" else -1
    risk=sign*(entry-sl)+roundtrip_cost
    reward=sign*(tp-entry)-roundtrip_cost
    if sign*(entry-sl)<=0 or reward<=0: raise ValueError("invalid geometry")
    pending=np.ones(len(a),bool);active=np.zeros(len(a),bool);filled=np.zeros(len(a),bool)
    gain=np.zeros(len(a));wins=np.zeros(len(a),bool);loss=np.zeros(len(a),bool)
    for i in range(a.shape[1]):
        px=a[:,i]
        # At a discrete step crossing both entry and SL, invalidate pending;
        # never assume favorable intrastep ordering.
        pending &= sign*(px-sl)>0
        if i<=ttl_steps:
            new=pending & (sign*(px-entry)<=0)
            pending[new]=False;active[new]=True;filled[new]=True
        else: pending[:]=False
        stop=active & (sign*(px-sl)<=0);target=active & (sign*(px-tp)>=0)
        loss[stop]=True;wins[target&~stop]=True
        gain[stop]=-1.;gain[target&~stop]=reward/risk;active[stop|target]=False
    gain[active]=(sign*(a[active,-1]-entry)-roundtrip_cost)/risk
    n=len(a);nf=int(filled.sum());eff=float(gain.mean())
    return dict(fill_pct=100*nf/n,rr_net=reward/risk,p_tp_pct=100*int(wins.sum())/nf if nf else None,
                p_sl_pct=100*int(loss.sum())/nf if nf else None,ev_r=float(gain[filled].mean()) if nf else None,ev_eff=eff,
                mc_lcb_95=eff-1.645*float(gain.std(ddof=1))/math.sqrt(n) if n>1 else None,
                timeout_pct=100*int(active.sum())/nf if nf else None,calibrated=False)
