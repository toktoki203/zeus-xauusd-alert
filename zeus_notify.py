"""Private Telegram sender for the existing approved chat. Read-only research; no trade execution."""
import argparse,math,os
from zoneinfo import ZoneInfo
from datetime import datetime,timedelta,timezone
import requests
from zeus_quant_engine import STATE_FILE,DATA,OUT,VN,atomic,read_json
DELIVERY=DATA/"telegram_delivery.json"
PLAN=DATA/"telegram_plan.tmp"
SYMS=("XAUUSD","BTCUSD","USTEC")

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

def make_plan(snap,previous,now,bootstrap=False,allow_daily=True):
    output=[];reserve=valid_reservations(previous,now)
    v=now.astimezone(VN)
    session=pre_session(now)
    active=active_session(now)
    def add(key,text,once=False,image=None):
        old=reserve.get(key)
        if old and (once or now-datetime.fromisoformat(old)<timedelta(hours=1)):return False
        reserve[key]=now.isoformat();output.append({"caption":text,"image":image});return True
    assets=snap.get("assets") or {}
    # A single neutral startup confirmation on first rollout. No trading call.
    if bootstrap and not session and not active:
        statuses="\n".join(f"{sym}: {fmt((assets.get(sym) or {}).get('action_gate','WAIT'))} | {fmt((assets.get(sym) or {}).get('source','NO_FEED'))}" for sym in SYMS)
        gold=assets.get("XAUUSD") or {}
        image=gold.get("snapshot_image") if gold.get("snapshot_image")=="snapshots/XAUUSD_amd_latest.png" and age_ok(gold,now) else None
        sent=add("BOOTSTRAP:V43",("ZEUS v4.3+ · RADAR ONLINE\nKiểm tra kết nối bot / dữ liệu, không phải tín hiệu đặt lệnh.\n"+statuses+"\nNhận bản tin phiên và cảnh báo xung khi đủ dữ liệu. PASS vẫn khóa.")[:1000],True,image)
        # Avoid both startup + regular briefings in the same run.
        if sent:return output,reserve
    gold=assets.get("XAUUSD") or {}
    from zeus_bybit import SOURCE as BYBIT_SOURCE
    btc=assets.get("BTCUSD") or {}
    if btc.get("source")==BYBIT_SOURCE and btc.get("data_mode")=="NO_FEED":
        add("BYBIT:NO_FEED","⚪ ZEUS v6.1 · BTCUSDT.P · WAIT\nBybit không trả dữ liệu đã xác nhận: "+fmt(btc.get("reason"))+"\nKhông dùng OKX, Twelve Data hoặc giá cũ. Không có snapshot giá.",True)
    elif btc.get("source")==BYBIT_SOURCE and age_ok(btc,now):
        if "BYBIT:NO_FEED" in reserve and btc.get("snapshot_image"):
            if add("BYBIT:RECOVER:"+str(btc.get("closed_at")),"🟢 ZEUS v6.1 · BTCUSDT.P · Bybit đã khôi phục dữ liệu\nSnapshot M30 · nghiên cứu, không phải lệnh.",True,btc["snapshot_image"]):
                reserve.pop("BYBIT:NO_FEED",None)
    daily_key=f"DAILY_AMD:{v.date()}:XAUUSD"
    daily_pending=allow_daily and daily_amd_ready(gold,now) and daily_key not in reserve
    if daily_pending and not session and not active:
        if add(daily_key,daily_amd_caption(gold,now),True,gold["snapshot_image"]):
            output[-1]["require_image"]=True
    for sym in SYMS:
        d=assets.get(sym)
        if not isinstance(d,dict):continue
        image=d.get("snapshot_image") if d.get("snapshot_image")=="snapshots/"+sym+"_amd_latest.png" and age_ok(d,now) else None
        if session:
            slot,name,opening=session
            title=f"TRƯỚC PHIÊN {name} · mở {opening:%H:%M} VN"
            body=caption(sym,d,title,now) if age_ok(d,now) else (
                f"ZEUS · {sym} · {title}\nĐỨNG NGOÀI — chưa có nến mới được xác nhận. "
                f"Nguồn {fmt(d.get('source'))} · Nến cuối {fmt(d.get('timestamp_vn'))}")
            merged_daily=sym=="XAUUSD" and daily_pending and image is not None
            if merged_daily:
                body=daily_amd_caption(d,now,"AMD NGÀY + "+title)
            if add(f"BRIEFING:{v.date()}:{slot}:{sym}",body,True,image):
                output[-1]["deadline"]=opening.isoformat()
                if merged_daily:
                    reserve[daily_key]=now.isoformat()
                    output[-1]["require_image"]=True
            continue
        if active and sym=="XAUUSD":
            slot,name,local=active
            prefix=f"IN_SESSION:{local.date()}:{slot}:XAUUSD:"
            key=prefix+f"{local.hour:02d}"
            recent=any(k.startswith(prefix) and now-datetime.fromisoformat(stamp)<timedelta(minutes=50)
                       for k,stamp in reserve.items())
            if not recent:
                fresh=(fresh_amd_snapshot(d,now) and (d.get("amd_plan") or {}).get("asia_complete") is True)
                if fresh:
                    text=in_session_caption(d,now,name)
                else:
                    text=(f"ZEUS · XAUUSD | TRONG PHIÊN {name} · {v:%H:%M %d/%m} VN\n"
                          f"WAIT — dữ liệu/ảnh AMD chưa đủ hoặc nến đã cũ. Nguồn {fmt(d.get('source'))}; "
                          f"nến cuối {fmt(d.get('timestamp_vn'))}. Không phát mức giá/lệnh chưa xác minh.")
                if add(key,text,True,image if fresh else None):
                    output[-1]["deadline"]=(now+timedelta(minutes=10)).isoformat()
                    if fresh:
                        output[-1]["require_image"]=True
                        if daily_pending:reserve[daily_key]=now.isoformat()
            continue
        if d.get("data_mode")!="LIVE_API" or not age_ok(d,now):continue
        if d.get("action_gate")=="PRE_EXPANSION":
            add(f"{sym}:PRE_EXPANSION",caption(sym,d,"PRE_EXPANSION",now),image=image)
        # No PASS dispatch unless actual live execution has been independently calibrated.
    from zeus_v6_tactical import enhance_notify_plan
    output,reserve=enhance_notify_plan(snap,previous,now,output,reserve,bootstrap=bootstrap,allow_daily=allow_daily)
    return output,reserve

def send_plan(msgs,token,chat):
    from zeus_v6_tactical import telegram_plain
    confirmed=0
    for msg in msgs:
        try:
            deadline=msg.get("deadline")
            if deadline and datetime.now(timezone.utc)>=datetime.fromisoformat(deadline):
                print("Briefing expired before delivery")
                continue
            img=msg.get("image")
            if img and img not in {"snapshots/"+sym+"_amd_latest.png" for sym in SYMS}:raise ValueError("Invalid image")
            path=OUT/(img or "")
            if msg.get("require_image") and (not img or not path.is_file()):
                raise ValueError("Required AMD image is missing")
            if img and path.is_file():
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
        msgs,res=make_plan(snap,read_json(DELIVERY,{}),now,a.bootstrap and event!="push",allow_daily=event!="push")
        atomic(DELIVERY,res);atomic(PLAN,msgs);print("Planned",len(msgs));return
    msgs=read_json(PLAN,[]);PLAN.unlink(missing_ok=True);send_plan(msgs,token,chat)

if __name__=="__main__":main()
