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

def caption(sym,d,kind,now):
    a=d.get("amd_plan") or {};m=d.get("candle_3d") or {};liq=d.get("liquidity_map") or {}
    def v(k):return fmt(d.get(k))
    def av(k,other=None):return fmt(a.get(k,d.get(other or k)))
    return (f"ZEUS v4.3+ · {sym} — {kind} / {d.get('action_gate','WAIT')} ({now.astimezone(VN):%H:%M %d/%m})\n"
      f"Nguồn: {v('source')} | {v('data_mode')}\nGiá: {v('price')} · Nến đóng {v('timestamp_vn')} ICT\n"
      f"AMD {av('amd_phase')} | RK {v('r_k')} | W2 {v('w2_z')} | VR {v('vr_t')}\n"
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

def make_plan(snap,previous,now,bootstrap=False):
    output=[];reserve=valid_reservations(previous,now)
    v=now.astimezone(VN)
    session=pre_session(now)
    def add(key,text,once=False,image=None):
        old=reserve.get(key)
        if old and (once or now-datetime.fromisoformat(old)<timedelta(hours=1)):return False
        reserve[key]=now.isoformat();output.append({"caption":text,"image":image});return True
    assets=snap.get("assets") or {}
    # A single neutral startup confirmation on first rollout. No trading call.
    if bootstrap and not session:
        statuses="\n".join(f"{sym}: {fmt((assets.get(sym) or {}).get('action_gate','WAIT'))} | {fmt((assets.get(sym) or {}).get('source','NO_FEED'))}" for sym in SYMS)
        gold=assets.get("XAUUSD") or {}
        image=gold.get("snapshot_image") if gold.get("snapshot_image")=="snapshots/XAUUSD_amd_latest.png" and age_ok(gold,now) else None
        sent=add("BOOTSTRAP:V43",("ZEUS v4.3+ · RADAR ONLINE\nKiểm tra kết nối bot / dữ liệu, không phải tín hiệu đặt lệnh.\n"+statuses+"\nNhận bản tin phiên và cảnh báo xung khi đủ dữ liệu. PASS vẫn khóa.")[:1000],True,image)
        # Avoid both startup + regular briefings in the same run.
        if sent:return output,reserve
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
            if add(f"BRIEFING:{v.date()}:{slot}:{sym}",body,True,image):
                output[-1]["deadline"]=opening.isoformat()
            continue
        if d.get("data_mode")!="LIVE_API" or not age_ok(d,now):continue
        if d.get("action_gate")=="PRE_EXPANSION":
            add(f"{sym}:PRE_EXPANSION",caption(sym,d,"PRE_EXPANSION",now),image=image)
        # No PASS dispatch unless actual live execution has been independently calibrated.
    return output,reserve

def send_plan(msgs,token,chat):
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
            if img and path.is_file():
                with path.open("rb") as photo:
                    r=requests.post("https://api.telegram.org/bot"+token+"/sendPhoto",data={"chat_id":chat,"caption":msg["caption"]},files={"photo":photo},timeout=25)
            else:
                r=requests.post("https://api.telegram.org/bot"+token+"/sendMessage",json={"chat_id":chat,"text":msg["caption"]},timeout=15)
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
        msgs,res=make_plan(snap,read_json(DELIVERY,{}),now,a.bootstrap and os.getenv("GITHUB_EVENT_NAME")!="push")
        atomic(DELIVERY,res);atomic(PLAN,msgs);print("Planned",len(msgs));return
    msgs=read_json(PLAN,[]);PLAN.unlink(missing_ok=True);send_plan(msgs,token,chat)

if __name__=="__main__":main()

