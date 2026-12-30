"""Read-only ZEUS research. Never signs in, sends alerts, or places orders."""
import argparse, json, math, os, tempfile, threading
from datetime import datetime, timezone, timedelta
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

UTC = timezone.utc
VN = ZoneInfo("Asia/Ho_Chi_Minh")
ROOT = Path(__file__).resolve().parent
DATA = Path(os.getenv("ZEUS_DATA_DIR", ROOT / "data"))
OUT = Path(os.getenv("ZEUS_OUTPUT_DIR", ROOT / "docs"))
STATE_FILE = OUT / "zeus_radar_state.json"
GAMMA_FILE = DATA / "gamma_levels.json"
AUDIT = OUT / "signal_history.jsonl"
from zeus_market_policy import (CORE_SYMBOLS, FOREX_SYMBOLS, SYMBOLS, TD, BITGET_BTC_SOURCE,
                                BITGET_BTC_BASIS, BITGET_BTC_INSTRUMENT, source_label, source_basis, market_status,
                                fallback_status, canonical_symbol, display_symbol, _tracker_active,
                                final_close, research_bar_allowed)
from zeus_td_budget import check_td_budget, TDQuotaBlocked
# Legacy constants are kept as explicit non-current source identifiers only,
# not selectable feeds. Existing Twelve Data spot setups must never be
# evaluated with the Bitget perpetual price/volume sequence.
TD_BTC_SOURCE = "Twelve Data BTC/USD spot (không phải perp)"
TD_BTC_BASIS = "TWELVE_DATA:BTC/USD"
SOURCES = {sym:source_label(sym) for sym in SYMBOLS}
_LOCK = threading.Lock()
_FILE = threading.RLock()

def now(): return datetime.now(UTC)
def read_json(path, default):
    try:
        v=json.loads(path.read_text(encoding="utf-8"))
        return v if isinstance(v,type(default)) else default
    except (OSError, ValueError):
        return default

def atomic(path,doc):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,delete=False) as f:
        tmp=f.name
        try:
            json.dump(doc,f,ensure_ascii=False,allow_nan=False)
            f.flush(); os.fsync(f.fileno())
        except BaseException:
            Path(tmp).unlink(missing_ok=True); raise
    try: os.replace(tmp,path)
    finally: Path(tmp).unlink(missing_ok=True)

def amd_clock(t=None):
    vn=(t or now()).astimezone(VN)
    shift=1 if 4<=vn.month<=10 else 0
    starts=(6-shift,14-shift,16-shift,24-shift)
    minute=vn.hour*60+vn.minute
    bounds=[x*60 for x in starts]
    names=("A · Tích lũy","M · Quan sát quét","D · Phân phối")
    phase=next((v for i,v in enumerate(names) if bounds[i]<=minute<bounds[i+1]),"Ngoài cửa sổ")
    delta=next((b-minute for b in bounds if b>minute), 1440+bounds[0]-minute)
    return {"amd_phase":phase,"now_vn":vn.strftime("%d/%m/%Y %H:%M:%S"),"next_in":f"{delta//60}h {delta%60:02d}m"}

def read_state():
    return read_json(STATE_FILE,{"updated_at":None,"amd_phase":amd_clock()["amd_phase"],"assets":{}})

def save_gamma(symbol,call_wall,gamma_flip,put_wall,source,as_of):
    if symbol not in SYMBOLS: raise ValueError("Mã không hỗ trợ.")
    p=[float(x) for x in (put_wall,gamma_flip,call_wall)]
    if not all(math.isfinite(x) and x>0 for x in p) or not p[0]<p[1]<p[2]:
        raise ValueError("Cần Put Wall < Gamma Flip < Call Wall, đều dương.")
    if not str(source).strip() or len(str(source))>300: raise ValueError("Cần nguồn Options Chain cụ thể.")
    dt=pd.Timestamp(as_of)
    if pd.isna(dt): raise ValueError("Cần ngày hoặc giờ Options Chain.")
    if dt.tzinfo is None: dt=dt.tz_localize(VN)
    if dt.tz_convert("UTC").date()>now().date(): raise ValueError("Ngày nguồn không thể ở tương lai.")
    row=dict(call_wall=p[2],gamma_flip=p[1],put_wall=p[0],source=str(source).strip(),as_of=dt.isoformat())
    with _FILE:
        data=read_json(GAMMA_FILE,{})
        data[symbol]=row; atomic(GAMMA_FILE,data)
    return row

def gamma_info(symbol, price, t):
    r=read_json(GAMMA_FILE,{}).get(symbol)
    if not isinstance(r,dict): return dict(gex_regime="N/A",gamma_flip=None,call_wall=None,put_wall=None)
    try:
        stamp=pd.Timestamp(r["as_of"]).to_pydatetime()
        stale=not 0 <= (t-stamp).total_seconds() <= 24*3600
        g=float(r["gamma_flip"]); c=float(r["call_wall"]); p=float(r["put_wall"])
        if not (0<p<g<c<1e10): raise ValueError
        label="Cũ / chưa tới thời điểm tham chiếu" if stale else "Trên Flip khai báo · chưa xác minh GEX" if price>=g else "Dưới Flip khai báo · chưa xác minh GEX"
        return dict(gex_regime=label,gamma_flip=g,call_wall=c,put_wall=p,gamma_source=r["source"],gamma_as_of=r["as_of"],gamma_stale=stale,gamma_instrument=r.get("instrument"))
    except (ValueError,TypeError,KeyError,OverflowError):
        return dict(gex_regime="N/A",gamma_flip=None,call_wall=None,put_wall=None)

def read_history(limit=50):
    limit=max(1,min(200,int(limit)))
    try:
        with _FILE: rows=AUDIT.read_text(encoding="utf-8").splitlines()[-limit:]
    except OSError: return []
    results=[]
    for line in rows:
        try: results.append(json.loads(line))
        except ValueError: pass
    return results[::-1]

def _audit(d):
    if d["action_gate"] not in ("PRE_EXPANSION","PASS_LONG","PASS_SHORT"): return
    with _FILE:
        if any(x.get("symbol")==d["symbol"] and x.get("closed_at")==d["closed_at"] and x.get("action_gate")==d["action_gate"] for x in read_history(200)):
            return
        AUDIT.parent.mkdir(parents=True,exist_ok=True)
        with AUDIT.open("a",encoding="utf-8") as f:
            f.write(json.dumps({k:d.get(k) for k in ("symbol","closed_at","action_gate","r_k","w2_z","ev_eff","source")},ensure_ascii=False,allow_nan=False)+"\n")

def load_csv(raw, symbol=None):
    import io
    if len(raw)>8_000_000: raise ValueError("CSV vượt 8 MB.")
    f=pd.read_csv(io.BytesIO(raw))
    f.columns=f.columns.str.strip().str.lower()
    if f.columns.duplicated().any(): raise ValueError("CSV có tên cột trùng.")
    cols=["timestamp","open","high","low","close"]
    if any(c not in f for c in cols): raise ValueError("CSV cần timestamp,open,high,low,close.")
    # Metadata is declarative, never independent source verification.
    if symbol=="BTCUSD":
        new_venue = "venue" in f and f["venue"].astype(str).str.strip().str.upper().eq("BITGET").all()
        for col, expected in (("instrument","BTCUSDT" if new_venue else "BTC-USDT-SWAP"), ("price_basis","TRADES"), ("venue","BITGET" if new_venue else "OKX")):
            if col in f and not f[col].astype(str).str.strip().str.upper().eq(expected).all():
                raise ValueError(f"CSV BTC: {col} phải là {expected}.")
    opens = False
    if "timestamp_kind" in f:
        kinds=set(f["timestamp_kind"].astype(str).str.strip().str.lower())
        if kinds not in ({"open"},{"close"}):
            raise ValueError("timestamp_kind phải đồng nhất: open hoặc close.")
        opens=kinds=={"open"}
    if opens and "confirm" not in f:
        raise ValueError("Giờ mở nến cần cột confirm để xác định nến đã đóng.")
    if "confirm" in f:
        flags=f["confirm"].astype(str).str.strip()
        if not flags.isin(("0","1")).all(): raise ValueError("confirm phải là 0 hoặc 1.")
        f=f.loc[flags.eq("1")].copy()
    # Legacy timestamps are declared as CLOSE by the file format.
    rawtime=f["timestamp"].astype(str)
    if not rawtime.str.contains(r"(?:Z|[+-][0-9]{2}:[0-9]{2})$",regex=True).all():
        raise ValueError("Timestamp đóng nến phải có múi giờ, ví dụ 2026-12-23T03:00:00Z.")
    f["timestamp"]=pd.to_datetime(rawtime,utc=True,format="mixed")
    if opens: f["timestamp"] += pd.Timedelta(minutes=15)
    return validate(f[cols+(["volume"] if "volume" in f else [])].set_index("timestamp"))

def validate(f):
    cols=["open","high","low","close"]
    f=f.copy().sort_index()
    f[cols]=f[cols].astype(float)
    if "volume" in f:
        v=pd.to_numeric(f["volume"],errors="coerce")
        f["volume"]=v.where(np.isfinite(v)&(v>=0))
    f=f[cols+(["volume"] if "volume" in f else [])]
    f.index=f.index.as_unit("ns")
    if f.index.has_duplicates: raise ValueError("Timestamp trùng.")
    if len(f)<325 or not np.isfinite(f[cols].to_numpy()).all() or (f[cols].to_numpy()<=0).any():
        raise ValueError("Cần tối thiểu 325 nến M15 OHLC hữu hạn và dương.")
    valid=(f.high>=f[["open","close","low"]].max(axis=1)) & (f.low<=f[["open","close","high"]].min(axis=1))
    if not valid.all() or (f.index.asi8%(900*10**9)!=0).any():
        raise ValueError("OHLC không hợp lệ hoặc nến không căn theo M15.")
    return f.tail(4000)

# Retired historical diagnostic adapter. No automated/manual scanner or
# preflight invokes OKX. Kept temporarily for provenance migration regression.
def _okx_page(path, **params):
    from urllib.error import HTTPError, URLError
    from zeus_feed_errors import FeedFailure, provider_failure
    stage="LATEST" if path=="candles" else "HISTORY"
    url="https://www.okx.com/api/v5/market/"+path+"?"+urlencode(dict(instId="BTC-USDT-SWAP",bar="15m",**params))
    try:
        with urlopen(url,timeout=9) as res:
            doc=json.load(res)
    except HTTPError as error:
        # Read a bounded error response only to recover a documented numeric
        # code; never emit its body, message, headers, URL or exception text.
        code=None
        try:
            body=json.loads(error.read(65536))
            if isinstance(body,dict): code=body.get("code")
        except Exception:
            pass
        raise provider_failure("OKX",stage=stage,code=code,http_status=error.code) from None
    except (TimeoutError,):
        raise FeedFailure("NETWORK_TIMEOUT",stage=stage) from None
    except URLError as error:
        reason="NETWORK_TIMEOUT" if isinstance(error.reason,TimeoutError) else "NETWORK_UNREACHABLE"
        raise FeedFailure(reason,stage=stage) from None
    except OSError:
        raise FeedFailure("NETWORK_UNREACHABLE",stage=stage) from None
    except (ValueError,TypeError):
        raise FeedFailure("RESPONSE_INVALID",stage=stage) from None
    if not isinstance(doc,dict):
        raise FeedFailure("RESPONSE_INVALID",stage=stage)
    if str(doc.get("code"))!="0":
        raise provider_failure("OKX",stage=stage,code=doc.get("code"))
    if not isinstance(doc.get("data"),list):
        raise FeedFailure("RESPONSE_INVALID",stage=stage)
    return doc["data"]

def get_okx(t=None):
    from zeus_feed_errors import FeedFailure
    t=t or now()
    try:
        raw=_okx_page("candles",limit=300)
        if not raw: raise FeedFailure("INSUFFICIENT_HISTORY",stage="LATEST")
        for i in range(10):
            last=min(int(r[0]) for r in raw)
            page=_okx_page("history-candles",limit=100,after=last)
            new=[r for r in page if int(r[0])<last]
            if not new: break
            raw.extend(new)
        # Confirm flag belongs to this exact trade-candle endpoint. Exclude
        # future or malformed timestamps; no mark price or synthetic volume.
        deadline=int(pd.Timestamp(t).timestamp()*1000)
        rows={int(r[0])+900000:r[1:6] for r in raw if len(r)>8 and str(r[8])=="1"
              and int(r[0])+900000<=deadline}
        if len(rows)<325: raise FeedFailure("INSUFFICIENT_HISTORY",stage="VALIDATION")
        f=pd.DataFrame.from_dict(rows,orient="index",columns=["open","high","low","close","volume"])
        f.index=pd.to_datetime(f.index,unit="ms",utc=True)
        f=validate(f)
    except FeedFailure:
        raise
    except (ValueError,TypeError,IndexError,KeyError,OverflowError):
        raise FeedFailure("INVALID_CANDLES",stage="VALIDATION") from None
    if "volume" not in f or not f.volume.notna().all():
        raise FeedFailure("INVALID_CONTRACT_VOLUME",stage="VALIDATION")
    if (np.diff(f.index.asi8)!=900*10**9).any():
        raise FeedFailure("CANDLE_GAPS",stage="VALIDATION")
    return f

def get_bitget(t=None):
    from zeus_bitget import candles, attach_oi
    t=t or now()
    f=candles(t)
    return attach_oi(f,t)


def aggregate(f,n,anchor_h=0):
    # Complete H1/H4 only; bucket labels represent close, never the opening time.
    delta=pd.Timedelta(hours=anchor_h)
    shifted=f.copy()
    shifted.index=shifted.index-delta
    groups=shifted.resample(f"{n}h",closed="right",label="right")
    out=groups.agg(dict(open="first",high="max",low="min",close="last"))
    # Preserve real volume only when every constituent M15 volume is
    # available; never fill/approximate a missing input with zero.
    if "volume" in shifted:
        out["volume"]=groups["volume"].sum(min_count=n*4)
    out=out.loc[groups.size()==n*4].dropna(subset=["open","high","low","close"])
    out.index=out.index+delta
    return out

def wma(v,n):
    w=np.arange(1,n+1,dtype=float); w/=w.sum()
    return v.rolling(n).apply(lambda a: float(a@w),raw=True)

def rma(v,n):
    return v.ewm(alpha=1/n,adjust=False,min_periods=n).mean()

def wkb_reject(gamma):
    return 1 - 1/(1+math.exp(2*float(np.clip(gamma,-3,5))))

def w2_pulse(ret,window=24,baseline=60):
    # For equal-length uniform empirical samples, sorted values are quantile pairs.
    r=np.asarray(ret[-(2*window+baseline+1):],float)
    seq=[math.sqrt(float(np.mean((np.sort(r[i-2*window:i-window])-np.sort(r[i-window:i]))**2)))
         for i in range(2*window,len(r)+1)]
    seq=np.diff(seq)  # v_W2 per M15 bar
    if len(seq)<=baseline: raise ValueError("Thiếu mẫu cho W₂.")
    past=seq[-1-baseline:-1]; sd=np.std(past)
    return (seq[-1]-float(np.mean(past)))/float(sd) if sd>1e-14 else None

def simulate(p,mu,sigma,seed=430023,h=72,dt=.25,n=60000,ns=30000,*,display=None):
    # Research-only log-price diffusion. df=4.5 is scaled to unit variance.
    # Jump sizes are centered normal with 1 hourly sigma; lambda is 0.13 per day.
    def q(size,m,s,rs,label):
        rng=np.random.default_rng(rs)
        xs=np.zeros(size)
        s=s/p; m=m/p
        steps=round(h/dt)
        for step in range(1,steps+1):
            jumps=rng.poisson(.13*dt/24,size=size)
            z=rng.standard_t(4.5,size=size)*math.sqrt((4.5-2)/4.5)
            xs+=(m-.5*s*s)*dt+s*math.sqrt(dt)*z+s*np.sqrt(jumps)*rng.standard_normal(size)
            if display is not None and (step*dt in (1,2,4,6,12,24,36,48,60) or step==steps):
                from zeus_motion import capture
                capture(display.setdefault(label,{}),step*dt,p*np.exp(np.clip(xs,-50,50)),step==steps)
        return [round(float(x),4) for x in np.quantile(p*np.exp(np.clip(xs,-50,50)),[.1,.5,.9])]
    return q(n,mu,sigma,seed,"base"),q(ns,mu*.70,sigma*1.15,seed+1,"stress")

def diagnostics(f,symbol):
    # Daily context: BTC UTC day; gold/index research day aligned to 17:00 New York.
    last=f.index[-1]
    offset=0 if symbol=="BTCUSD" else (17-int(last.tz_convert("America/New_York").utcoffset().total_seconds()/3600))%24
    con=last.floor("D")+pd.Timedelta(hours=offset)
    if last<=con: con-=pd.Timedelta(days=1)
    d=f.loc[f.index>con]
    if d.empty: raise ValueError("Thiếu dữ liệu trong phiên nghiên cứu.")
    h1=aggregate(f,1,offset); h4=aggregate(f,4,offset)
    if len(h1)<20 or len(h4)<20: raise ValueError("Thiếu 20 nến H1/H4 trọn vẹn; nên dùng ít nhất 600 nến M15.")
    e=lambda s,n: float(s.ewm(span=n,adjust=False,min_periods=n).mean().iloc[-1])
    p=float(f.close.iloc[-1]); hi=float(d.high.max()); lo=float(d.low.min()); op=float(d.open.iloc[0])
    elapsed=(last-con).total_seconds()/3600
    e10,e20,e50,e1,e4=e(f.close,10),e(f.close,20),e(f.close,50),e(h1.close,20),e(h4.close,20)
    sma=float(f.close.tail(20).mean()); hma=float(wma(2*wma(f.close,4)-wma(f.close,9),3).iloc[-1])
    rg=hi-lo
    park=rg/(2*math.sqrt(math.log(2))*math.sqrt(max(elapsed,6)))
    struct=.65*abs(e50-e10)+.35*abs(e1-p)
    diff=f.close.diff().where(f.index.to_series().diff().eq(pd.Timedelta(minutes=15))).dropna()
    realized=float(diff.tail(60).std(ddof=1))*2
    sigma=.70*park+.30*realized
    if sigma<=1e-12: raise ValueError("Biến động bằng 0; không đủ dữ liệu tính.")
    sd15=sigma/2
    gk=(.5*np.log(f.high/f.low)**2-(2*math.log(2)-1)*np.log(f.close/f.open)**2).clip(lower=0)
    rv60=math.sqrt(gk.iloc[-60:].mean())
    if rv60<=1e-12: raise ValueError("RV60 bằng 0.")
    vr=math.sqrt(gk.iloc[-5:].mean())/rv60
    er=abs(p-op)/max(rg,1e-12)
    up, dn=f.high.diff(),-f.low.diff()
    tr=pd.concat([f.high-f.low,(f.high-f.close.shift()).abs(),(f.low-f.close.shift()).abs()],axis=1).max(axis=1)
    atr=rma(tr,14).clip(lower=1e-12)
    di_plus=100*rma(up.where((up>dn)&(up>0),0),14)/atr
    di_minus=100*rma(dn.where((dn>up)&(dn>0),0),14)/atr
    adx=float(rma((100*(di_plus-di_minus).abs()/(di_plus+di_minus).clip(lower=1e-12)),14).iloc[-1])
    mu=float(np.clip((.35*(e10-e20)+.25*(p-e1)+.25*(p-sma)+.15*(p-e4))*np.clip(adx/22,.55,1.35),-.35*sigma,.35*sigma))
    rk=(abs(mu)/(.14*sigma))*(.65+.70*er)*(adx/18)
    regime="BOUND_STATE" if rk<1 else "TRANSITION" if rk<1.25 else "SCATTERING_BULL" if mu>0 else "SCATTERING_BEAR"
    ema=f.close.ewm(span=5,adjust=False).mean()
    vel=ema.diff(3)/3
    v=float(vel.iloc[-1]); a=float(vel.diff(3).iloc[-1]/3)
    bz=(p-lo)/sd15; dz=(hi-p)/sd15
    guard=("SQUEEZE_BULL" if bz>=3 and v>0 and a>0 else "SQUEEZE_BEAR" if dz>=3 and v<0 and a<0
           else "VETO_SHORT_LIMIT" if bz>=1.5 and v*a<0 and v>0 else "VETO_LONG_LIMIT" if dz>=1.5 and v*a<0 and v<0 else
           "VETO_LIMIT" if max(bz,dz)>=1.5 and v*a<0 else "CLEAR")
    ret=np.log(f.close).diff().where(f.index.to_series().diff().eq(pd.Timedelta(minutes=15))).dropna()
    w2=w2_pulse(ret)
    z20=(p-sma)/(1.6*sd15)
    return dict(price=p,regime=regime,r_k=float(rk),w2_z=None if w2 is None else round(w2,3),vr_t=round(vr,3),
        v43_guard=guard,bounce_z=round(bz,3),drop_z=round(dz,3),er_day=round(er,4),adx=round(adx,3),
        z20_model=round(z20,3),market_lock=abs(z20)>=1.5,
        pre_expansion=bool(w2 is not None and w2>=2 and vr<.95),
        sigma_1h=sigma,sigma_m15=sd15,mu_1h=mu,sigma_park_1h=park,sigma_realized_1h=realized,trend_scale=adx/18,sigma_struct=struct,
        h1_close_min30=float(h1.close.tail(30).min()),h1_close_max30=float(h1.close.tail(30).max()),day_open=op,day_high=hi,day_low=lo,sample_m15=len(f),sample_h1=len(h1),sample_h4=len(h4),
        session_anchor_utc=offset, v_t=v,a_t=a)

def no_feed(sym,reason):
    return dict(symbol=sym,source="Không có feed đã xác nhận",action_gate="WAIT",reason=reason,stale=True,amd_plan=None,vol_surface=None,liquidity_map=None,candle_3d=None,rule_matrix=[],
                gamma_flip=None,call_wall=None,put_wall=None,net_gex=None,vanna_bias=None,charm_bias=None,
                wkb_reject_pct=None,ev_eff=None,stress_lcb=None,p_win_pct=None,rr_net=None,entry=None,sl_star=None,tp_target=None,ticket=None)

def scan_one(sym,f,t):
    f=validate(f)
    if f.index[-1]>t: raise ValueError("Có nến đóng trong tương lai hoặc timestamp mở chưa được đổi sang đóng.")
    gaps=int(np.sum(np.diff(f.index.asi8[-101:])!=900*10**9))
    if sym=="BTCUSD" and gaps:
        raise ValueError("Chuỗi M15 crypto không liên tục.")
    d=diagnostics(f,sym)
    from zeus_motion import motion
    display={}
    q,s=simulate(d["price"],d["mu_1h"],d["sigma_1h"],display=display)
    d.update(motion=motion(f),model_display=display)
    bar=f.index[-1].to_pydatetime(); age=(t-bar).total_seconds()
    stale=age>20*60
    pre=d["pre_expansion"] and not stale
    reason=("Nến đã cũ; chỉ xem phân phối nghiên cứu." if stale else
            "W₂ phát hiện xung sớm; đây không phải kèo vào lệnh." if pre else
            "Chưa có cấu hình gamma WKB, chi phí, mô hình khớp và kiểm định stress ngoài mẫu.")
    base=no_feed(sym,reason); base.update(d)
    from zeus_amd_snapshot import amd_levels
    base.update(amd_levels(f))
    base.update(gamma_info(sym,d["price"],t))
    wall_guard=gamma_wall_guard(base)
    base["gamma_wall_guard"]=wall_guard
    base["execution_gate"]="WAIT"
    base["gate_checks"]=gate_checks(base)
    base["reason"]="Chưa đủ dữ liệu WKB cấu trúc, phí/khớp và stress OOS; không có phiếu lệnh." if not stale else reason
    base.update(action_gate="PRE_EXPANSION" if pre else "WAIT", stale=stale, timestamp_vn=bar.astimezone(VN).strftime("%d/%m/%Y %H:%M"),
                closed_at=bar.isoformat(),age_minutes=round(age/60,1),
                mc_q10=q[0],mc_q50=q[1],mc_q90=q[2],mc_stress_q10=s[0],mc_stress_q50=s[1],mc_stress_q90=s[2],
                mc_horizon_hours=72,n_mc=60000,n_stress=30000,mc_seed=430023,gaps_last_100=gaps)
    return base

def gamma_wall_guard(d):
    if d.get("gamma_stale") is not False or not d.get("gamma_source") or d.get("gamma_independently_verified") is not True:
        return "UNVERIFIED"
    p=d["price"]; sigma=d["sigma_m15"]
    if abs(d["call_wall"]-p)<=sigma: return "VETO_LONG"
    if abs(d["put_wall"]-p)<=sigma: return "VETO_SHORT"
    return "CLEAR"

def gate_checks(d):
    def ge(k,x):
        v=d.get(k)
        return isinstance(v,(float,int)) and math.isfinite(v) and v>=x
    side=d.get("side")
    return {"source":d.get("execution_source_verified") is True,
            "fresh":d.get("stale") is False,
            "rk":ge("r_k",1.25),
            "wkb":ge("wkb_reject_pct",90),
            "rr":ge("rr_net",3.0),
            "ev":ge("ev_eff",.25),
            "stress":ge("stress_lcb",1e-12) and d.get("stress_oos_validated") is True,
            "guard":d.get("v43_guard")=="CLEAR",
            "gamma":d.get("gamma_wall_guard")=="CLEAR",
            "side":side in ("LONG","SHORT") and d.get("regime")==("SCATTERING_BULL" if side=="LONG" else "SCATTERING_BEAR")}

def execution_gate(d):
    # This build does not have a calibrated/order-venue-verified candidate generator.
    # Gate is testable but scan does not pass fabricated values into it.
    return "PASS_"+d["side"] if all(gate_checks(d).values()) else "WAIT"

# Historical proxy adapter kept only for direct research compatibility;
# the autonomous/explicit scan path never calls it.
PROXY={"XAUUSD":"GC=F","BTCUSD":"BTC-USD","USTEC":"^NDX"}

def get_twelve(sym,t):
    import requests
    from zeus_feed_errors import FeedFailure, provider_failure
    if sym not in TD: raise FeedFailure("SYMBOL_NOT_ALLOWED",stage="SERIES")
    key=os.getenv("TWELVE_DATA_API_KEY") or os.getenv("TWELVEDATA_API_KEY")
    if not key: raise FeedFailure("MISSING_KEY",stage="SERIES")
    try:
        response=requests.get("https://api.twelvedata.com/time_series",
            params={"symbol":TD[sym],"interval":"15min","outputsize":2200,"timezone":"UTC"},
            headers={"Authorization":"apikey "+key},timeout=20)
    except requests.Timeout:
        raise FeedFailure("NETWORK_TIMEOUT",stage="SERIES") from None
    except requests.RequestException:
        raise FeedFailure("NETWORK_UNREACHABLE",stage="SERIES") from None
    status=response.status_code
    if status==429:
        raise TDQuotaBlocked("PROVIDER_429")
    try:
        doc=response.json()
    except (ValueError,TypeError):
        if status>=400: raise provider_failure("TWELVE",stage="SERIES",http_status=status) from None
        raise FeedFailure("RESPONSE_INVALID",stage="SERIES") from None
    code=doc.get("code") if isinstance(doc,dict) else None
    if str(code)=="429": raise TDQuotaBlocked("PROVIDER_429")
    if status>=400 or isinstance(doc,dict) and doc.get("status")=="error":
        raise provider_failure("TWELVE",stage="SERIES",code=code,http_status=status)
    if not isinstance(doc,dict):
        raise FeedFailure("RESPONSE_INVALID",stage="SERIES")
    meta=doc.get("meta",{})
    if not isinstance(meta,dict) or str(meta.get("symbol","")).upper()!=TD[sym].upper() or meta.get("interval")!="15min":
        raise FeedFailure("METADATA_MISMATCH",stage="VALIDATION")
    try:
        f=pd.DataFrame(doc.get("values",[]))
        if f.empty: raise FeedFailure("INSUFFICIENT_HISTORY",stage="VALIDATION")
        f.index=pd.to_datetime(f.datetime,utc=True)+pd.Timedelta(minutes=15)
        # Grace for feed publication: exclude a candle that just ended.
        f=f.loc[f.index<=t-pd.Timedelta(seconds=45),["open","high","low","close"]+(["volume"] if "volume" in f else [])]
        f=f.loc[[research_bar_allowed(sym,stamp.to_pydatetime()) for stamp in f.index]]
        if len(f)<325: raise FeedFailure("INSUFFICIENT_HISTORY",stage="VALIDATION")
        return validate(f)
    except FeedFailure:
        raise
    except (ValueError,TypeError,IndexError,KeyError,AttributeError,OverflowError):
        raise FeedFailure("INVALID_CANDLES",stage="VALIDATION") from None

def get_twelve_orb_h1(t):
    """One source-locked, metered H1 history call (open-labelled UTC)."""
    import requests
    key=os.getenv("TWELVE_DATA_API_KEY") or os.getenv("TWELVEDATA_API_KEY")
    if not key: raise ValueError("Missing Twelve Data key")
    response=requests.get("https://api.twelvedata.com/time_series",
        params={"symbol":TD["XAUUSD"],"interval":"1h","outputsize":5000,"timezone":"UTC"},
        headers={"Authorization":"apikey "+key},timeout=20)
    if response.status_code==429: raise TDQuotaBlocked("PROVIDER_429")
    response.raise_for_status()
    doc=response.json()
    if str(doc.get("code"))=="429": raise TDQuotaBlocked("PROVIDER_429")
    meta=doc.get("meta",{})
    if doc.get("status")=="error" or str(meta.get("symbol","")).upper()!=TD["XAUUSD"] or meta.get("interval")!="1h":
        raise ValueError("Wrong H1 metadata")
    raw=pd.DataFrame(doc.get("values",[]))
    if raw.empty: raise ValueError("No H1 data")
    raw.index=pd.to_datetime(raw.datetime,utc=True)
    raw=raw.loc[raw.index+pd.Timedelta(hours=1)<=t-pd.Timedelta(seconds=45),["open","high","low","close"]]
    raw=raw.loc[[all(research_bar_allowed("XAUUSD",(stamp.to_pydatetime()+timedelta(minutes=m))) for m in (15,30,45,60)) for stamp in raw.index]]
    # validate exact alignment, finite prices & ordering before feature calculation;
    # avoid the M15 validator's 4000 row trimming.
    raw=raw.astype(float).sort_index()
    if raw.empty or raw.index.has_duplicates or not (raw.index==raw.index.floor("h")).all() or not np.isfinite(raw.to_numpy()).all() or not (raw>0).all().all() or not ((raw.high>=raw[["open","close","low"]].max(axis=1)) & (raw.low<=raw[["open","close","high"]].min(axis=1))).all():
        raise ValueError("Invalid H1 candles")
    return raw

def _orb_attach(d,f,t,*,allow_new,fetch_h1):
    from zeus_ny_orb import STATE, VERSION, state_valid, process, active
    path=DATA/STATE
    if path.exists():
        try: state=json.loads(path.read_text(encoding="utf-8"))
        except (ValueError,OSError):state=None
    elif os.getenv("ZEUS_ORB_INIT")=="1" and pd.Timestamp("2026-12-20",tz="UTC")<=pd.Timestamp(t)<pd.Timestamp("2027-01-04",tz="UTC"):
        state={"version":VERSION}; atomic(path,state)
    else:
        state=None
    if not state_valid(state):
        d["ny_orb"]={"status":"WAIT_STATE_UNVERIFIED","version":VERSION,"ticket":None}
        return True
    try:
        was_active=active(state)
        state,status,events=process(state,f,t,fetch_h1,allow_new=allow_new)
        atomic(path,state)
        d["ny_orb"]={"status":status,"version":VERSION,"ticket":state.get("ticket"),"events":events}
        return was_active or active(state) or status.startswith("WAIT_H1_GAP")
    except Exception as e:
        d["ny_orb"]={"status":"WAIT_DATA_INVALID","version":VERSION,"ticket":state.get("ticket"),"events":[]}
        # Never assume flat after failed state evaluation.
        return True


def get_proxy(sym,t):
    import yfinance as yf
    f=yf.download(PROXY[sym],interval="15m",period="30d",progress=False,auto_adjust=False,threads=False,timeout=15)
    if f.empty: raise ValueError("Proxy không có nến")
    if isinstance(f.columns,pd.MultiIndex): f.columns=f.columns.get_level_values(0)
    f.columns=f.columns.str.lower()
    if f.index.tz is None: raise ValueError("Proxy thiếu timezone")
    f.index=f.index.tz_convert("UTC")+pd.Timedelta(minutes=15)
    return validate(f.loc[f.index<=t-pd.Timedelta(seconds=45),["open","high","low","close"]+(["volume"] if "volume" in f else [])].dropna(subset=["open","high","low","close"]))

def _tracker_snapshot():
    """Strict read: malformed existing tracker is not equivalent to empty."""
    path=DATA/"active_setups.json"
    if not path.exists(): return {}
    try:
        doc=json.loads(path.read_text(encoding="utf-8"))
        if isinstance(doc,list): doc={"XAUUSD":doc}
        if not isinstance(doc,dict) or not all(isinstance(v,list) for v in doc.values()):
            return None
        return doc
    except (ValueError,OSError): return None

def _inactive(sym, reason, mode, *, closed_at=None):
    result=no_feed(sym,reason)
    result.update(source=source_label(sym),data_mode=mode,snapshot_image=None,
                  display_symbol=display_symbol(sym),source_basis=source_basis(sym),
                  v6_plan={"version":"6.1" if sym=="BTCUSD" else "6.0",
                           "status":"WAIT_"+mode,"verdict":"WAIT"},
                  v6_active=None,v6_events=[])
    if closed_at is not None: result["closed_at"]=closed_at
    return result

def run_cycle(*,uploads=None,live_bitget=True,force_briefing=False,offline=False,symbols=None,persist_tracker=True):
    if uploads and not offline: raise ValueError("CSV chỉ được dùng với offline=True.")
    if not _LOCK.acquire(blocking=False): raise RuntimeError("Một lượt quét đang chạy.")
    try:
        t=now(); assets={}; budget=None
        prior_tracker=_tracker_snapshot() if not offline else {}
        # If tracker is unavailable, do not mutate or infer any modeled fills.
        can_track=persist_tracker and not offline and prior_tracker is not None
        requested=tuple(dict.fromkeys(canonical_symbol(x) for x in symbols)) if symbols is not None else CORE_SYMBOLS
        if offline and uploads and symbols is None:
            requested=tuple(dict.fromkeys(requested+tuple(canonical_symbol(x) for x in uploads)))
        if not requested or any(x not in SYMBOLS for x in requested): raise ValueError("Mã không hỗ trợ.")
        def scan(sym):
            nonlocal budget
            policy="OFFLINE"
            if not offline:
                policy,reason=market_status(sym,t)
                if policy not in ("OPEN","CLOSE_ONLY"):
                    return _inactive(sym,reason,policy)
                # Operator-held sources remain visible as NO_FEED without
                # repeatedly calling a verified restricted/unentitled provider.
                # Existing simulated state is retained and no cross-feed fill.
                held={x.strip().upper() for x in os.getenv("ZEUS_FEED_HOLD", "").split(",")}
                if sym in held:
                    return _inactive(sym,"Nguồn tạm khóa sau kiểm tra feed; không thay thế venue","NO_FEED")
            try:
                mode="CSV_REPLAY"
                if offline:
                    if uploads and sym in uploads: f=load_csv(uploads[sym],sym); source="CSV chưa xác minh"
                    elif (DATA/(sym+"_M15.csv")).exists(): f=load_csv((DATA/(sym+"_M15.csv")).read_bytes(),sym); source="CSV chưa xác minh"
                    else: raise ValueError("Không có CSV offline")
                elif sym=="BTCUSD":
                    if not live_bitget: return _inactive(sym,"Bitget disabled; no alternate price feed","NO_FEED")
                    f=get_bitget(t); source=BITGET_BTC_SOURCE; mode="LIVE_API"
                else:
                    if budget is None: budget=check_td_budget()
                    budget.consume()
                    try:
                        f=get_twelve(sym,t)
                    except TDQuotaBlocked:
                        budget.block()
                        raise
                    source=source_label(sym); mode="ALTERNATE"
                clock=now()
                if not offline:
                    if f.empty: raise ValueError("Không có nến đã đóng")
                    latest=f.index[-1].to_pydatetime()
                    if latest>clock: raise ValueError("Nến tương lai")
                    if policy=="CLOSE_ONLY" and latest!=final_close(sym,t):
                        return _inactive(sym,"Final eligible M15 not verified; no tracker change","STALE",closed_at=latest.isoformat())
                    if clock-latest>pd.Timedelta(minutes=20):
                        return _inactive(sym,"Stale M15 feed; no setup or tracker change","STALE",closed_at=latest.isoformat())
                d=scan_one(sym,f,clock); d.update(source=source,data_mode=mode,execution_source_verified=False,
                    display_symbol=display_symbol(sym),source_basis=source_basis(sym) if not offline else "UNVERIFIED_CSV",
                    scan_phase=policy)
                if mode!="LIVE_API":
                    d.update(action_gate="WAIT",reason="Nguồn nghiên cứu / CSV không xác nhận lệnh trên venue chuẩn.",pre_expansion=False)
                # Gamma values are valid only for the exact series and price units.
                if mode!="LIVE_API" or d.get("gamma_instrument")!=BITGET_BTC_INSTRUMENT or d.get("gamma_stale") is not False:
                    d.update(gex_regime="N/A · chưa khớp nguồn",gamma_flip=None,call_wall=None,put_wall=None,gamma_wall_guard="UNVERIFIED",
                             gamma_source=None,gamma_as_of=None,gamma_instrument=None,gamma_stale=None)
                from zeus_amd_plan import build_amd_plan
                from zeus_diagnostics import build_diagnostics
                d["amd_plan"]=build_amd_plan(f,d,sym)
                # Internal extrema are inputs only. Keep the published v2 asset schema stable.
                d.pop("h1_close_min30",None)
                d.pop("h1_close_max30",None)
                from zeus_amd_plan import daily_buckets
                bounds=[]
                if d["amd_plan"]["htf_high"] is not None:
                    for stamp in f.index[-24:]:
                        prior=daily_buckets(f.loc[f.index<stamp],sym)[-10:]
                        if len(prior)!=10: continue
                        bounds.append((stamp,min(x["low"] for x in prior),max(x["high"] for x in prior)))
                htf_bounds=pd.DataFrame(bounds,columns=["timestamp","htf_low","htf_high"]).set_index("timestamp") if bounds else None
                d.update(build_diagnostics(f,htf_bounds=htf_bounds))
                from zeus_options import load_surface
                instrument=BITGET_BTC_INSTRUMENT if mode=="LIVE_API" else TD[sym] if mode=="ALTERNATE" else "UNVERIFIED_CSV"
                d["vol_surface"].update(load_surface(DATA/"options_surface.json",sym,instrument,now()))
                d["provenance"]={"ohlcv_feed":source,"mode":mode,"closed_at":d["closed_at"],"price_basis":"trade candles" if mode=="LIVE_API" else "provider OHLC; not execution venue",
                    "volume_basis":"Bitget BTC base trade volume" if mode=="LIVE_API" else "provider-reported; volume type unverified" if "volume" in f and f.volume.notna().any() else "UNAVAILABLE",
                    "options_gamma":d.get("gex_regime"),"options_surface_sabr":d["vol_surface"]["options_surface_status"],"liquidity_heatmap":"STRUCTURAL_OHLC_POOL (not L2 DOM)"}
                d["gate_checks"]=gate_checks(d)
                criteria={"source":"Exact execution venue + independent validation","fresh":"Closed bar age <= 20m","rk":">= 1.25","wkb":">=90% independently calibrated","rr":">=3.0 after costs","ev":">=+0.25R","stress":"Positive same-feed OOS stress LCB","guard":"CLEAR","gamma":"Verified instrument + wall clearance","side":"Aligned scattering regime"}
                values={"source":d["execution_source_verified"],"fresh":d["age_minutes"],"rk":d["r_k"],"wkb":d.get("wkb_reject_pct"),"rr":d.get("rr_net"),"ev":d.get("ev_eff"),"stress":d.get("stress_lcb"),"guard":d.get("v43_guard"),"gamma":d.get("gamma_wall_guard"),"side":d.get("side")}
                d["rule_matrix"]=[{"rule":k,"status":"PASS" if ok else "BLOCK","value":values[k],"threshold":criteria[k]} for k,ok in d["gate_checks"].items()]
                d["rule_matrix"].append({"rule":"HTF EQ chop","status":"BLOCK" if d["amd_plan"]["in_eq_chop"] else "UNVERIFIED" if d["amd_plan"]["htf_pos_pct"] is None else "CONTEXT","value":d["amd_plan"]["htf_zone"]})
                if sym=="BTCUSD" and source==BITGET_BTC_SOURCE:
                    from zeus_v61_reversal import early_context
                    d["early_reversal"]=early_context(f)
                    d["snapshot_timeframe"]="M30"
                    from zeus_bitget import evidence
                    d["open_interest"]=evidence(f)
                    d["provenance"]["quote_volume_basis"]="Bitget USDT quote turnover" if "quote_volume" in f else "UNAVAILABLE"
                    d["provenance"]["oi_basis"]="Bitget period-end OI (base BTC, quote USDT notional); exact close alignment, historical availability unverified"
                    for tf,minutes in (("M15",15),("M30",30)):
                        for event in d["early_reversal"][tf].get("events",[]):
                            event["oi_evidence"]=evidence(f,event["closed_at"],minutes)
                from zeus_v6_tactical import attach_v6_plan
                orb_block=False
                if sym=="XAUUSD" and can_track and os.getenv("ZEUS_ORB_ENABLED")=="1":
                    def fetch_orb_h1():
                        budget.consume()
                        try:return get_twelve_orb_h1(t)
                        except TDQuotaBlocked:
                            budget.block();raise
                    unresolved={k:v for k,v in prior_tracker.items() if k in ("XAUUSD","XAUUSD_LEGACY_FEED")}
                    orb_block=_orb_attach(d,f,t,allow_new=policy=="OPEN" and not _tracker_active(unresolved),fetch_h1=fetch_orb_h1)
                attach_v6_plan(d, f, sym, t, data_dir=DATA, offline=not can_track,block_new=orb_block)
                if not can_track and not offline and prior_tracker is None:
                    d["tracker_warning"]="TRACKER_STATE_INVALID; no lifecycle mutation"
                # Existing authorized replay scope only; Actions artifacts are public. Never
                # add new Bitget/FX/oil raw bars to public artifacts. Decisions remain logged.
                if not offline and os.getenv("ZEUS_REPLAY_CAPTURE") == "1" and sym in ("XAUUSD","USTEC"):
                    try:
                        from zeus_replay_audit import capture_frame
                        capture_frame(f, d, sym, DATA / "replay_run", captured_at=now().isoformat(),
                                      run_id=os.getenv("GITHUB_RUN_ID", ""), sha=os.getenv("GITHUB_SHA", ""))
                    except Exception as audit_exc:
                        import sys
                        print("ZEUS_REPLAY_CAPTURE_FAILED " + sym + " " + type(audit_exc).__name__, file=sys.stderr)
                if not offline:
                    from zeus_amd_snapshot import render_snapshot
                    try:
                        from zeus_amd_forward import render_forward
                        dest=OUT/"snapshots"/(sym+"_amd_latest.png")
                        if sym=="BTCUSD" and source==BITGET_BTC_SOURCE:
                            if d.get("stale"):
                                raise ValueError("Stale BTC candle")
                            from zeus_v61_snapshot import render_crypto_snapshot
                            render_crypto_snapshot(f,d,dest)
                        else:
                            try:
                                forward=render_forward(d,dest,f=f)
                            except (ValueError,OSError,ImportError,ArithmeticError):
                                forward=False
                            if not forward:
                                render_snapshot(f,d,dest)
                        d["snapshot_image"]="snapshots/"+sym+"_amd_latest.png"
                    except (ValueError,OSError,ImportError):
                        d["snapshot_image"]=None
                if not offline and d.get('snapshot_image'):
                    try:
                        from zeus_visual_snapshot import render_distribution_card, render_4layer_structural_card
                        for name,fn in [('distribution',render_distribution_card),('profile',render_4layer_structural_card)]:
                            dest=Path("snapshots")/(sym+"_"+name+".png")
                            fn(d,f,OUT/dest)
                            d[name+'_image']=dest.as_posix()
                    except Exception as exc:
                        d["additional_card_error"]=type(exc).__name__
                return d
            except TDQuotaBlocked:
                return _inactive(sym,"Twelve Data quota unavailable; no retries", "QUOTA_BLOCKED")
            except Exception as e:
                # No raw exception strings or request URLs (may contain credentials).
                if offline:
                    row=no_feed(sym,"NO_FEED / DATA_INVALID · "+type(e).__name__)
                    row.update(source="CSV offline — no verified input",data_mode="NO_FEED",
                               display_symbol=display_symbol(sym),source_basis="UNVERIFIED_CSV",
                               snapshot_image=None,v6_plan={"version":"6.1" if sym=="BTCUSD" else "6.0",
                                                            "status":"WAIT_NO_FEED","verdict":"WAIT"},
                               v6_active=None,v6_events=[])
                    return row
                return _inactive(sym,"NO_FEED / DATA_INVALID · "+type(e).__name__,"NO_FEED")
        for sym in requested:
            assets[sym]=scan(sym)
            if not offline and persist_tracker: _audit(assets[sym])
        # Forex fallback is never an alternate source. Explicit/manual,
        # replay and no-track calls never add unrequested instruments.
        fallback, fallback_reason=(False,"EXPLICIT_OR_REPLAY")
        if symbols is None and can_track:
            # Previous published state may retain an unresolved active setup
            # when a GitHub cache was not restored; do not infer a flat book.
            last=read_state().get("assets",{})
            previous_active={k:[v["v6_active"]] for k,v in last.items()
                             if k in CORE_SYMBOLS and isinstance(v,dict) and isinstance(v.get("v6_active"),dict)}
            if any((v.get("ny_orb") or {}).get("status") not in (None,"WAIT") for v in assets.values()):
                fallback,fallback_reason=False,"ORB_ACTIVE_OR_UNVERIFIED"
            elif _tracker_active(previous_active):
                fallback,fallback_reason=False,"PREVIOUS_SNAPSHOT_ACTIVE"
            else:
                fallback,fallback_reason=fallback_status(assets,prior_tracker,_tracker_snapshot(),t)
            if fallback:
                for sym in FOREX_SYMBOLS:
                    assets[sym]=scan(sym)
                    if persist_tracker: _audit(assets[sym])
        snap=dict(schema_version=2,engine_version="4.3-plus-motion-research",updated_at=now().isoformat(),
                  amd_phase=amd_clock()["amd_phase"],assets=assets,
                  scan_policy={"core":list(CORE_SYMBOLS),"forex_fallback":fallback_reason,
                               "twelve_symbol_requests":budget.attempted if budget else 0,
                               "twelve_quota":budget.reason if budget else "NOT_REQUESTED",
                               "twelve_usage_probes":budget.probe_attempted if budget else 0})
        atomic(STATE_FILE,snap); return snap
    finally: _LOCK.release()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--once",action="store_true"); p.add_argument("--offline",action="store_true")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--symbols",nargs="+",type=canonical_symbol,choices=SYMBOLS,
                   help="Explicit source-locked symbols only; no automatic Forex expansion")
    p.add_argument("--no-track",action="store_true",help="No simulated tracker mutation/events (manual snapshots)")
    p.add_argument("--plan","--engine",dest="plan",type=canonical_symbol,choices=SYMBOLS,help="Read last saved snapshot; does not fetch or notify")
    args=p.parse_args()
    if args.self_test:
        import unittest
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(str(ROOT/"tests"),pattern="test_zeus_math.py"))
        raise SystemExit(0 if result.wasSuccessful() else 1)
    if args.plan:
        state=read_state();asset=state.get("assets",{}).get(args.plan)
        print(json.dumps({"updated_at":state.get("updated_at"),"symbol":args.plan,"mode":"SAVED_SNAPSHOT_ONLY","asset":asset or no_feed(args.plan,"No saved snapshot")},ensure_ascii=False,indent=2))
    else:
        print(json.dumps(run_cycle(offline=args.offline,symbols=args.symbols,persist_tracker=not args.no_track),ensure_ascii=False,indent=2))
