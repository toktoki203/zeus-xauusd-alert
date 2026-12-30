"""Shared display-only plan for Telegram and AMD charts.
Never creates a setup, modifies a tracker, or turns watch levels into orders.
"""
import math
from zeus_market_policy import source_label, source_basis, SYMBOLS

def number(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) and x>0

def px(x):
    return f"{x:,.2f}" if number(x) else "—"

def exact_source(sym,d):
    return sym in SYMBOLS and d.get("source")==source_label(sym) and d.get("data_mode")==("LIVE_API" if sym=="BTCUSD" else "ALTERNATE") and d.get("stale") is False

def ticket_valid(sym,s):
    if not isinstance(s,dict) or s.get("source_basis")!=source_basis(sym) or s.get("symbol") not in (None,sym) or s.get("side") not in ("BUY","SELL"):
        return False
    if not all(number(s.get(k)) for k in ("entry","sl","tp1","tp2")):return False
    e,sl,t1,t2=(s[k] for k in ("entry","sl","tp1","tp2"))
    # Active position can trail stop beyond initial entry after TP1.
    return ((s["side"]=="BUY" and t2>=t1>e and (sl<e or s.get("state") in ("ACTIVE","SWING_HOLD"))) or
            (s["side"]=="SELL" and t2<=t1<e and (sl>e or s.get("state") in ("ACTIVE","SWING_HOLD"))))

def view_plan(sym,d):
    """Read only source-locked levels. Watch targets are reference zones, not trade levels."""
    empty=dict(kind="UNAVAILABLE",bias="WAIT",reason="Nguồn thiếu/cũ",levels=[],ticket=None,buy=None,sell=None,tracked=False)
    if not exact_source(sym,d):return empty
    v=d.get("v6_plan") or {};a=d.get("amd_plan") or {}
    active=d.get("v6_active") or {}
    orb=(d.get("ny_orb") or {}).get("ticket") or {}
    tracked=False
    if sym=="XAUUSD" and orb.get("state") in ("PENDING","ACTIVE") and ticket_valid(sym,orb):
        s=orb;tracked=True
    elif active.get("state") in ("PENDING","ACTIVE","SWING_HOLD") and ticket_valid(sym,active):
        s=active;tracked=True
    elif v.get("status") in ("SIGNAL_BUY","SIGNAL_SELL"):
        side=v["status"].split("_")[-1]
        # attach_v6_plan source-binds the accepted candidate, not the legacy raw setup.
        s=next((x for x in (v.get("setup_candidate"),v.get("setup")) if ticket_valid(sym,x) and x.get("side")==side),None)
    else:s=None
    if s:
        return dict(kind="TICKET",bias=s["side"],reason=str(s.get("zone_tag") or s.get("model") or "Setup mô phỏng")[:45],
                    ticket=s,buy=None,sell=None,tracked=tracked,levels=[(label,s[key],color) for label,key,color in
                    (("ENTRY","entry","#60a5fa"),("SL","sl","#f17680"),("TP1","tp1","#29b792"),("TP2","tp2","#29b792"))])
    bias={"BULLISH_CONTEXT":"Thiên tăng","BEARISH_CONTEXT":"Thiên giảm"}.get(a.get("bias"),"Trung tính")
    reason="Chờ MSS + retest"
    if v.get("block_reason")=="EARLY_TRAP_VETO_LONG":
        bias="Long bị chặn";reason="Đuối lực · chờ MSS giảm"
    elif v.get("block_reason") in ("WAIT_MSS_FVG","BTC_RESEARCH_COST_EV_GATE"):
        reason="Chờ MSS/FVG" if v["block_reason"]=="WAIT_MSS_FVG" else "Chưa đạt cost/EV/R:R"
    elif v.get("block_reason") in ("BITGET_VOLUME_UNAVAILABLE_OR_WARMUP","BITGET_VOLUME_UNAVAILABLE"):
        reason="Thiếu volume xác nhận"
    elif "BSL Judas" in str(v.get("amd_phase","")):
        reason="v6: nghi quét BSL · chờ MSS giảm"
    elif "SSL Judas" in str(v.get("amd_phase","")):
        reason="v6: nghi quét SSL · chờ MSS tăng"
    buy=v.get("watch_buy_above");sell=v.get("watch_sell_below")
    buy=buy if number(buy) else None; sell=sell if number(sell) else None
    # Contradictory cutoffs are not useful independent price thresholds.
    if buy is not None and sell is not None and buy<=sell:buy=sell=None
    if v.get("block_reason")=="EARLY_TRAP_VETO_LONG":buy=None
    levels=[]
    if buy is not None:levels.append(("WATCH > ",buy,"#29b792"))
    if sell is not None:levels.append(("WATCH < ",sell,"#f17680"))
    return dict(kind="WATCH",bias=bias,reason=reason,ticket=None,buy=buy,sell=sell,levels=levels,tracked=False)

def order_style(s):
    return "BREAKOUT" if str(s.get("model","")).startswith("NY_ORB") else "LIMIT"

def zone_text(s):
    zone=s.get("entry_zone")
    if isinstance(zone,(list,tuple)) and len(zone)==2 and all(number(x) for x in zone) and zone[0]<=s["entry"]<=zone[1]:
        return f"{px(zone[0])}–{px(zone[1])}"
    return None

def mc_fill_text(s):
    value=s.get("mc_fill_pct")
    # v6 tactical simulation has 16 M15 bars and entry TTL=8; this is not a calibrated prediction.
    if "mc_fill_pct" in s and isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and 0<=value<=100:
        return f"MC chạm ≤2h {value:.1f}% (mô phỏng)"
    return None

def compact(sym,d):
    p=view_plan(sym,d)
    if p["kind"]=="TICKET":
        s=p["ticket"]
        state={"PENDING":"chờ entry","ACTIVE":"chạm entry","SWING_HOLD":"swing"}.get(s.get("state"),"theo dõi") if p["tracked"] else "ứng viên"
        return f"{s['side']} {state} (mô phỏng) | E {px(s['entry'])} SL {px(s['sl'])} TP {px(s['tp1'])}/{px(s['tp2'])} | {p['reason']}"
    if p["kind"]=="UNAVAILABLE":return "Không đủ nến mới"
    if p["buy"] is None and p["sell"] is None:return f"{p['bias']} · WAIT | Chưa có mốc xác nhận"
    conditions=[]
    if p["buy"] is not None:conditions.append("BUY >"+px(p["buy"]))
    if p["sell"] is not None:conditions.append("SELL <"+px(p["sell"]))
    return f"{p['bias']} · WATCH | {' / '.join(conditions)} | {p['reason']}"

def chart_lines(p):
    if p["kind"]=="TICKET":
        s=p["ticket"]
        return [f"{s['side']} · {'THEO DÕI MÔ PHỎNG' if p['tracked'] else 'ỨNG VIÊN'} / thực thi WAIT",
                f"Entry {px(s['entry'])}  |  SL {px(s['sl'])}",f"TP1 {px(s['tp1'])}  |  TP2 {px(s['tp2'])}",p["reason"]]
    if p["kind"]=="UNAVAILABLE":return ["WAIT · nguồn thiếu/cũ", "Không hiển thị mốc lệnh"]
    return [f"{p['bias']} · PLAN ĐIỀU KIỆN",f"BUY > {px(p['buy'])}   |   SELL < {px(p['sell'])}",p["reason"]+"; đóng nến + retest.", "Entry / SL / TP1 / TP2: chưa xác nhận"]
