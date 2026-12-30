"""Private Telegram sender for the existing approved chat. Read-only research; no trade execution."""
import argparse,math,os
from zoneinfo import ZoneInfo
from datetime import datetime,timedelta,timezone
import requests
from zeus_quant_engine import STATE_FILE,DATA,OUT,VN,atomic,read_json
from zeus_market_policy import CORE_SYMBOLS, FOREX_SYMBOLS, SYMBOLS, display_symbol, is_crypto_only, source_label, source_basis
DELIVERY=DATA/"telegram_delivery.json"
PLAN=DATA/"telegram_plan.tmp"
SYMS=SYMBOLS

def fmt(a):
    if isinstance(a,(int,float)) and not isinstance(a,bool) and math.isfinite(a): return f"{a:,.2f}"
    return str(a)[:150] if a is not None else "—"

def analysis_line(a):
    if not a.get("plan_summary"):return ""
    return f"Phân tích thực chiến · {a['plan_summary']}\nFV_q H1 {fmt(a.get('fv_q'))} · Kịch bản tham khảo\n"

def caption(sym,d,kind,now):
    a=d.get("amd_plan") or {};m=d.get("candle_3d") or {};liq=d.get("liquidity_map") or {}
    def v(k):return fmt(d.get(k))
    def av(k,other=None):return fmt(a.get(k,d.get(other or k)))
    return (f"ZEUS v4.3+ · {sym} — {kind} / {d.get('action_gate','WAIT')} ({now.astimezone(VN):%H:%M %d/%m})\n"
      f"Nguồn: {v('source')} | {v('data_mode')}\nGiá: {v('price')} · Nến M15 đóng {v('timestamp_vn')} VN\n"
      f"AMD {av('amd_phase')} | RK {v('r_k')} | W2 {v('w2_z')} | VR {v('vr_t')}\n"
      f"{analysis_line(a)}"
      f"Regime {v('regime')} | Guard {v('v43_guard')}\n"
      f"Á {av('asia_low')}–{av('asia_high')} · {'đã chốt' if a.get('asia_complete',d.get('asia_complete')) else 'chưa chốt'}\n"
      f"HTF {av('htf_zone')} | Reversal tham chiếu {av('reversal_pivot','reversal_level')}\n"
      f"3D {fmt(m.get('current_archetype'))} | VP/TPO {fmt(liq.get('vpoc'))}/{fmt(liq.get('tpo_poc'))}\n"
      f"MC 72h (mô hình) {v('mc_q10')} / {v('mc_q50')} / {v('mc_q90')}\n"
      f"ĐỨNG NGOÀI — {v('reason')}\nKhông phải tín hiệu khớp lệnh.")[:1000]

def manual_plan_caption(sym,d,now):
    """Short, exact source-locked plan for the existing on-demand AMD route."""
    from zeus_plan_view import view_plan,px,zone_text,mc_fill_text,order_style
    p=view_plan(sym,d)
    version=(d.get("v6_plan") or {}).get("version") or ("6.1" if sym=="BTCUSD" else "6.0")
    frame=d.get("snapshot_timeframe") or "M15"
    title=f"ZEUS v{version} · {display_symbol(sym)} · AMD PLAN · M15"+(f"/ảnh {frame}" if frame!="M15" else "")+f" · {d.get('timestamp_vn','—')} VN"
    title+=" | "+source_label(sym)+(" (không phải OANDA)" if sym=="XAUUSD" else "")
    if not age_ok(d,now) or p["kind"]=="UNAVAILABLE":
        return title+"\nWAIT · Nguồn thiếu/cũ; không có plan."
    if p["kind"]=="TICKET":
        s=p["ticket"]
        state={"PENDING":"CHỜ ENTRY","ACTIVE":"CHẠM ENTRY","SWING_HOLD":"SWING"}.get(s.get("state"),"THEO DÕI") if p["tracked"] else "ỨNG VIÊN"
        zone=zone_text(s)
        entry=f"Entry: {px(s['entry'])}"+(f" (vùng {zone})" if zone else "")
        fill=mc_fill_text(s) if state in ("ỨNG VIÊN","CHỜ ENTRY") else None
        if fill:entry+=" · "+fill
        condition="hủy nếu chạm SL trước Entry" if state in ("ỨNG VIÊN","CHỜ ENTRY") else "theo dõi SL mô phỏng"
        from zeus_plan_view import number
        a=d.get("amd_plan") or {};inv=a.get("invalidation_h1")
        if number(inv) and ((s["side"]=="SELL" and a.get("bias")=="BEARISH_CONTEXT") or (s["side"]=="BUY" and a.get("bias")=="BULLISH_CONTEXT")):
            condition+=f"; bias gãy nếu H1 đóng {'>' if s['side']=='SELL' else '<'} {px(inv)}"
        return "\n".join((title,f"Xu hướng: {s['side']} {order_style(s)} · {state} / thực thi WAIT",entry,
                          f"Stoploss: {px(s['sl'])}",f"TP1/2: {px(s['tp1'])} / {px(s['tp2'])}",
                          f"Lý do: {p['reason']}; {condition}."))
    branches=[]
    if p["buy"] is not None:branches.append("BUY > "+px(p["buy"]))
    if p["sell"] is not None:branches.append("SELL < "+px(p["sell"]))
    return "\n".join((title,f"Xu hướng: {p['bias']} · PLAN ĐIỀU KIỆN",
                      ("Mốc chờ: "+" / ".join(branches)) if branches else "Mốc chờ: chưa xác nhận",
                      "Entry / SL / TP1 / TP2: —",f"Lý do: {p['reason']}; đóng M15 + retest."))

def age_ok(d,now,max_minutes=20):
    try:return d.get("stale") is False and timedelta(0)<=now-datetime.fromisoformat(d["closed_at"])<=timedelta(minutes=max_minutes)
    except (KeyError,ValueError,TypeError):return False

def valid_reservations(previous,now):
    reserve={}
    for k,t in previous.items():
        if not isinstance(k,str) or not isinstance(t,str): continue
        try:
            stamp=datetime.fromisoformat(t)
            if stamp.tzinfo is not None and 0<=(now-stamp).total_seconds() and (k=="BOOTSTRAP:V43" or now-stamp<=timedelta(days=7)):
                reserve[k]=stamp.isoformat()
        except (TypeError,ValueError):continue
    return reserve

def pre_session(now):
    """Half-hourly runner, local FX convention. No catch-up after the open."""
    for key,city,name in (("EU","Europe/London","London"),("US","America/New_York","New York")):
        local=now.astimezone(ZoneInfo(city))
        opening=local.replace(hour=8,minute=0,second=0,microsecond=0)
        if local.weekday()<5 and opening-timedelta(minutes=30)<=local<opening:
            return key,name,opening.astimezone(VN)
    return None

def active_session(now):
    """Core London/NY research windows, 08:00–12:00 local; DST from IANA."""
    for key,city,name in (("EU","Europe/London","London"),("US","America/New_York","New York")):
        local=now.astimezone(ZoneInfo(city))
        if local.weekday()<5 and 8<=local.hour<12:
            return key,name,local
    return None

def in_session_caption(d,now,name):
    """Fresh research only; never reinterpret ALTERNATE as live or WAIT as a trade."""
    a=d.get("amd_plan") or {}
    return (f"ZEUS · XAUUSD | TRONG PHIÊN {name} · {now.astimezone(VN):%H:%M %d/%m} VN\n"
        f"WAIT / NGHIÊN CỨU · Nguồn {fmt(d.get('source'))} (không phải OANDA)\n"
        f"Giá {fmt(d.get('price'))} · Nến M15 đóng {fmt(d.get('timestamp_vn'))}\n"
        f"AMD {fmt(a.get('amd_phase'))} | R_K {fmt(d.get('r_k'))} | W2 {fmt(d.get('w2_z'))} | VR {fmt(d.get('vr_t'))}\n"
        f"Guard {fmt(d.get('v43_guard'))} · Bias {fmt(a.get('bias'))}\n"
        f"Hộp Á {fmt(a.get('asia_low'))} – {fmt(a.get('asia_high'))} | EQ {fmt(a.get('asia_eq'))}\n"
        f"PDH / PDL {fmt(a.get('pdh'))} / {fmt(a.get('pdl'))} · Pivot {fmt(a.get('reversal_pivot'))}\n"
        f"{str(a.get('plan_summary') or 'Chờ cấu trúc xác nhận.')[:240]}\n"
        "Chưa có xác nhận lệnh; không đuổi giá.")[:1000]

def fresh_amd_snapshot(d,now):
    """Same-day fresh snapshot, independent of delivery session."""
    v=now.astimezone(VN)
    if v.weekday()>=5 or not age_ok(d,now):
        return False
    if d.get("source")!="Twelve Data XAU/USD" or d.get("data_mode")!="ALTERNATE":
        return False
    if d.get("snapshot_image")!="snapshots/XAUUSD_amd_latest.png":
        return False
    if datetime.fromisoformat(d["closed_at"]).astimezone(VN).date()!=v.date():
        return False
    a=d.get("amd_plan") or {}
    x=[a.get(k) for k in ("daily_open","asia_low","asia_high")]
    return all(isinstance(y,(int,float)) and not isinstance(y,bool) and math.isfinite(y) and y>0 for y in x) and x[1]<=x[2]

def daily_amd_ready(d,now):
    """One morning/day image; independent of hourly session delivery."""
    v=now.astimezone(VN)
    minute=v.hour*60+v.minute
    return 390<=minute<1200 and fresh_amd_snapshot(d,now)

def daily_amd_caption(d,now,kind="AMD NGÀY"):
    a=d.get("amd_plan") or {}
    def v(k): return fmt(a.get(k))
    def trap(k):
        x=a.get(k)
        return "–".join(fmt(y) for y in x) if isinstance(x,list) and len(x)==2 else "chưa xác nhận"
    return (f"ZEUS v4.3+ · XAUUSD — {kind} ({now.astimezone(VN):%H:%M %d/%m})\n"
        f"Nguồn: {fmt(d.get('source'))} (không phải OANDA). Nến M15 đóng: {fmt(d.get('timestamp_vn'))} VN\n"
        f"Giá {fmt(d.get('price'))} · Pha AMD {v('amd_phase')} · Gate {fmt(d.get('action_gate'))}\n"
        f"{analysis_line(a)}"
        f"PDH / PDL (ngày nghiên cứu): {v('pdh')} / {v('pdl')}\n"
        f"Daily Open {v('daily_open')} · Á {v('asia_low')}–{v('asia_high')} · EQ {v('asia_eq')} ({'đã chốt' if a.get('asia_complete') is True else 'tạm tính'})\n"
        f"BSL trap {trap('bsl_trap')} · SSL trap {trap('ssl_trap')}\n"
        f"Reversal tham chiếu {v('reversal_pivot')} · No-Chase {v('no_chase_low')} / {v('no_chase_high')}\n"
        f"Bias {v('bias')} · R_K {fmt(d.get('r_k'))} · W2 {fmt(d.get('w2_z'))} · Guard {fmt(d.get('v43_guard'))}\n"
        "WAIT: chờ sweep/reclaim, MSS, retest và các cổng đã kiểm định. Không xác nhận lệnh.")[:1000]

def briefing_slot(now):
    """Fixed VN briefing windows, one reservation per slot. No catch-up spam.

    A 60-minute delivery grace covers an ordinary half-hour cron delay;
    after the window, wait until the next scheduled briefing.
    """
    v=now.astimezone(VN)
    if is_crypto_only(now):
        slots=((8,0,"BTC cuối tuần"),)
    elif v.weekday()<5:
        slots=((14,30,"Đầu phiên Âu"),(19,30,"Đầu phiên Mỹ"))
    else:
        return None
    for hour,minute,label in slots:
        opening=v.replace(hour=hour,minute=minute,second=0,microsecond=0)
        deadline=opening+timedelta(minutes=60)
        if opening<=v<deadline:
            return f"BRIEF_V2:{v.date()}:{hour:02d}{minute:02d}",label,deadline
    return None


def source_ok(sym,d):
    if sym not in SYMBOLS:return False
    expected_mode="LIVE_API" if sym=="BTCUSD" else "ALTERNATE"
    return d.get("data_mode")==expected_mode and d.get("source")==source_label(sym)


def brief_asset_line(sym,d,now):
    """One concise source-locked research status; never invent missing levels."""
    d=d if isinstance(d,dict) else {}
    title=display_symbol(sym)
    source=str(d.get("source") or "NO_FEED")
    label="Bitget perp" if sym=="BTCUSD" else source_label(sym)
    if sym=="XAUUSD":label+=" (không phải OANDA)"
    if d.get("data_mode")=="MARKET_CLOSED":
        return f"· {title}: Đóng phiên"
    if d.get("data_mode")=="NO_FEED" and "tạm khóa" in str(d.get("reason","")):
        return f"· {title}: Tạm khóa feed"
    if not source_ok(sym,d) or not age_ok(d,now):
        status="Không đủ nến mới"
        if source!=source_label(sym):status="Nguồn sai/thiếu";label="kỳ vọng "+label
    else:
        from zeus_plan_view import compact
        status=compact(sym,d)
        closed=datetime.fromisoformat(d["closed_at"]).astimezone(VN)
        label+=f" · M15 {closed:%H:%M}"
    return f"· {title}: {status} | {label}"


def make_plan(snap,previous,now,bootstrap=False,allow_daily=True):
    """Only consolidated timed briefs and actual modeled lifecycle transitions.
    Legacy bootstrap/allow_daily arguments retained for callers. No bootstrap,
    WAIT heartbeat, recovery chatter, daily autonomous AMD or PRE_EXPANSION.
    """
    output=[];reserve=valid_reservations(previous,now)
    assets=snap.get("assets") or {}
    crypto_only=is_crypto_only(now)
    # Retained MARKET_CLOSED placeholders must never leak to weekend delivery.
    allowed=("BTCUSD",) if crypto_only else tuple(sym for sym in (*CORE_SYMBOLS,*FOREX_SYMBOLS) if sym in assets)
    allowed_assets={sym:assets[sym] for sym in allowed if sym in assets and isinstance(assets[sym],dict)}
    slot=briefing_slot(now) if allow_daily else None
    if slot:
        key,title,deadline=slot
        if key not in reserve:
            v=now.astimezone(VN)
            briefing_symbols=("BTCUSD",) if crypto_only else (*CORE_SYMBOLS,*(s for s in FOREX_SYMBOLS if s in allowed_assets and allowed_assets[s].get("data_mode")!="MARKET_CLOSED"))
            lines=[f"📊 ZEUS · {title} · {v:%H:%M %d/%m} VN",*(brief_asset_line(sym,assets.get(sym),now) for sym in briefing_symbols)]
            footer="WATCH = M15 đóng + retest; Entry/SL/TP chưa xác nhận. Nghiên cứu."
            # Keep the disclaimer and whole lines; avoid silent partial prices if all seven assets are present.
            while len("\n".join(lines+[footer]))>1000:
                largest=max(range(1,len(lines)),key=lambda j:len(lines[j]))
                # Fallback summaries remain explicit, with full details on the current dashboard.
                if len(lines[largest])<100:break
                title_only=lines[largest].split(":",1)[0]
                lines[largest]=title_only+": Xem plan chi tiết trên ZEUS Hub"
            lines.append(footer)
            # A single fresh chart may accompany the consolidated caption; no
            # independent photo/WAIT send. Conference of all assets stays one message.
            photo_sym="BTCUSD" if crypto_only else "XAUUSD"
            photo=allowed_assets.get(photo_sym) or {}
            image=None
            if source_ok(photo_sym,photo) and age_ok(photo,now) and photo.get("snapshot_image")==f"snapshots/{photo_sym}_amd_latest.png":
                image=photo["snapshot_image"]
            reserve[key]=now.isoformat()
            output.append({"key":key,"caption":"\n".join(lines)[:1000],"image":image,"deadline":deadline.isoformat()})
    from zeus_v6_tactical import enhance_notify_plan
    event_assets={sym:d for sym,d in allowed_assets.items() if age_ok(d,now) and source_ok(sym,d)}
    output,reserve=enhance_notify_plan({"assets":event_assets},previous,now,output,reserve,event_only=True)
    if "XAUUSD" in event_assets:
        from zeus_ny_orb import VERSION,BASIS
        import pandas as pd
        asset=event_assets["XAUUSD"]
        orb=asset.get("ny_orb") or {}
        labels={"NEW_SETUP":"ENTRY MÔ PHỎNG","TP1":"TP1 · CHỐT 60% / BE+0.05R cho 40%",
                "SL":"CHẠM SL","TP1_BE":"CHẠM BE","TP2":"CHẠM TP2",
                "TIME":"HẾT 24 NẾN H1","TP1_TIME":"HẾT 24 NẾN H1 SAU TP1"}
        for ev in orb.get("events",[]) if orb.get("version")==VERSION else []:
            if not isinstance(ev,dict):continue
            ticket=ev.get("ticket") or {};kind=ev.get("kind")
            if not isinstance(ticket,dict) or kind not in labels or ticket.get("source_basis")!=BASIS or ticket.get("model")!=VERSION or ticket.get("side") not in ("BUY","SELL"):continue
            key="ORB:"+str(ev.get("event_id"))
            if ev.get("event_id")!=str(ticket.get("id"))+":"+kind or key in reserve:continue
            try:
                stamp=pd.Timestamp(ev["closed_at"])
                if stamp.tzinfo is None or stamp>pd.Timestamp(asset["closed_at"]) or not timedelta(0)<=now-stamp<=timedelta(minutes=65):continue
                if not all(math.isfinite(float(ticket[k])) for k in ("entry","sl","tp1","tp2")):continue
            except (KeyError,TypeError,ValueError):continue
            side=ticket["side"]; icon="🟢" if side=="BUY" else "🔴"
            body=(f"🔔 ZEUS NY ORB V2 · XAUUSD · H1 · {stamp.tz_convert(VN):%d/%m %H:%M} VN\n"
                  f"{icon} {side} · {labels[kind]} (mô phỏng)\n"
                  f"📍 Entry: {fmt(ticket['entry'])}\n"
                  f"🛑 SL: {fmt(ticket['sl'])}\n"
                  f"🎯 TP1: {fmt(ticket['tp1'])} | TP2: {fmt(ticket['tp2'])}\n"
                  f"OR phá biên + EMA21/50 H1/D1 · Twelve Data XAU/USD (không phải OANDA) · WAIT thực thi, không xác nhận khớp broker.")
            reserve[key]=now.isoformat()
            output.append({"key":key,"caption":body,"image":None})
    return output,reserve

def append_requested_snapshots(snap, now, output, reserve, request, event):
    """Existing private Radar route, explicitly requested once per fresh symbol/bar.
    No additional data fetch, order, scheduler or publisher. Automatic runs ignore input.
    """
    requested={"XAUUSD":("XAUUSD",),"BTCUSD":("BTCUSD",),"core":("XAUUSD","BTCUSD")}.get(request,())
    if event!="workflow_dispatch" or not requested:return output,reserve
    result=list(output); reservations=dict(reserve)
    for sym in requested:
        if is_crypto_only(now) and sym!="BTCUSD":continue
        d=(snap.get("assets") or {}).get(sym) or {}
        if not source_ok(sym,d) or not age_ok(d,now):
            print("ZEUS_REQUEST_SNAPSHOT_SKIPPED",sym,"NO_FRESH_SOURCE")
            continue
        image=f"snapshots/{sym}_amd_latest.png"
        if d.get("snapshot_image")!=image:
            print("ZEUS_REQUEST_SNAPSHOT_SKIPPED",sym,"NO_CURRENT_IMAGE")
            continue
        # Do not send a duplicate picture if this run already has the session brief.
        key=f"REQUESTED_PLAN_V1:{sym}:{d['closed_at']}"
        if key in reservations or any(item.get("image")==image for item in result):
            print("ZEUS_REQUEST_SNAPSHOT_SKIPPED",sym,"ALREADY_RESERVED_OR_BRIEF")
            continue
        reservations[key]=now.isoformat()
        result.append(dict(key=key,caption=manual_plan_caption(sym,d,now),image=image,require_image=True))
    return result,reservations

def send_plan(msgs,token,chat):
    from zeus_v6_tactical import telegram_plain
    confirmed=0
    for msg in msgs:
        try:
            deadline=msg.get("deadline")
            if deadline and datetime.now(timezone.utc)>=datetime.fromisoformat(deadline):
                print("ZEUS_BRIEF_SKIPPED_EXPIRED")
                continue
            img=msg.get("image")
            if img and img not in {"snapshots/"+sym+"_amd_latest.png" for sym in SYMS}:raise ValueError("Invalid image")
            path=OUT/(img or "")
            image_ok=False
            if img and path.is_file():
                with path.open("rb") as handle:
                    image_ok=handle.read(8)==b"\x89PNG\r\n\x1a\n"
            if msg.get("require_image") and not image_ok:
                raise ValueError("Required AMD PNG image is missing or invalid")
            if image_ok:
                with path.open("rb") as photo:
                    r=requests.post("https://api.telegram.org/bot"+token+"/sendPhoto",data={"chat_id":chat,"caption":telegram_plain(msg["caption"])[:1000]},files={"photo":photo},timeout=25)
            else:
                r=requests.post("https://api.telegram.org/bot"+token+"/sendMessage",json={"chat_id":chat,"text":telegram_plain(msg["caption"])[:1000]},timeout=15)
            doc=r.json()
            if r.status_code!=200 or doc.get("ok") is not True or not isinstance(doc.get("result",{}).get("message_id"),int):
                raise ValueError("Unconfirmed API response")
            confirmed+=1
        except Exception:
            raise SystemExit("Telegram delivery failed/uncertain; no automatic retry (reservation retained).") from None
    print("Confirmed",confirmed,"Telegram messages")

def main():
    p=argparse.ArgumentParser();p.add_argument("step",choices=["plan","send"]);p.add_argument("--bootstrap",action="store_true");a=p.parse_args()
    token=os.getenv("TELEGRAM_BOT_TOKEN");chat=os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:raise SystemExit("Telegram secrets unavailable; not sent.")
    if a.step=="plan":
        now=datetime.now(timezone.utc);snap=read_json(STATE_FILE,{})
        try:
            if not timedelta(0)<=now-datetime.fromisoformat(snap["updated_at"])<=timedelta(minutes=20):raise ValueError
        except (KeyError,TypeError,ValueError):raise SystemExit("Missing/stale scan snapshot; not sent.")
        event=os.getenv("GITHUB_EVENT_NAME")
        msgs,res=make_plan(snap,read_json(DELIVERY,{}),now,allow_daily=event in (None,"schedule","workflow_dispatch"))
        msgs,res=append_requested_snapshots(snap,now,msgs,res,os.getenv("ZEUS_MANUAL_SNAPSHOT","none"),event)
        atomic(DELIVERY,res);atomic(PLAN,msgs);print("Planned",len(msgs));return
    msgs=read_json(PLAN,[]);PLAN.unlink(missing_ok=True);send_plan(msgs,token,chat)

if __name__=="__main__":main()
