"""Plan alerts, reserve delivery before network calls. Never retries ambiguous sends."""
import argparse,json,os
from datetime import datetime,timedelta,timezone
from pathlib import Path
import requests
from zeus_quant_engine import STATE_FILE,DATA,OUT,VN,atomic,read_json

DELIVERY=DATA/"telegram_delivery.json"
PLAN=DATA/"telegram_plan.tmp"
def caption(sym,d,kind,now):
    def v(k):
        a=d.get(k)
        return f"{a:,.2f}" if isinstance(a,(float,int)) else str(a or "—")
    return (f"ZEUS v4.3 · {sym} — {kind} / {d.get('action_gate','WAIT')} ({now.astimezone(VN):%H:%M %d/%m})\n"
      f"Giá: {v('price')} · {d.get('source','—')}\n"
      f"Nến đóng: {v('timestamp_vn')} · AMD: {v('amd_phase')}\n"
      f"Regime: {v('regime')} | RK {v('r_k')} | W2 {v('w2_z')} | VR {v('vr_t')}\n"
      f"Guard: {v('v43_guard')} | GEX: {v('gex_regime')}\n"
      f"Range Á: {v('asia_low')} — {v('asia_high')} | Open {v('amd_daily_open')}\n"
      f"Reclaim quan sát: {v('reversal_level')}\n"
      f"MC 72h: {v('mc_q10')} / {v('mc_q50')} / {v('mc_q90')}\n"
      f"ĐỨNG NGOÀI — {v('reason')}\nWatch: {v('watch_high')} / {v('watch_low')}")[:1000]

def make_plan(snap, previous, now):
    output=[]; reserve=dict(previous)
    v=now.astimezone(VN); minute=v.hour*60+v.minute
    slot="EU" if 865<=minute<=880 else "US" if 1165<=minute<=1180 else None
    def add(key,text,once=False,image=None):
        old=reserve.get(key)
        if old:
            if once: return
            try:
                if now-datetime.fromisoformat(old)<timedelta(hours=1): return
            except ValueError: return
        reserve[key]=now.isoformat();output.append({"caption":text,"image":image})
    assets=snap.get("assets",{})
    for sym,d in assets.items():
        if sym not in ("XAUUSD","BTCUSD","USTEC"): continue
        image=d.get("snapshot_image") if d.get("snapshot_image")=="snapshots/"+sym+"_amd_latest.png" else None
        if slot:
            add(f"BRIEFING:{v.date()}:{slot}:{sym}",caption(sym,dict(d,amd_phase=snap.get("amd_phase")),"BRIEFING",now),True,image)
        if d.get("data_mode")!="LIVE_API" or d.get("stale") is not False: continue
        try:
            if not timedelta(0)<=now-datetime.fromisoformat(d["closed_at"])<=timedelta(minutes=20): continue
        except (KeyError,ValueError,TypeError): continue
        if d.get("action_gate")=="PRE_EXPANSION":
            add(f"{sym}:PRE_EXPANSION",caption(sym,dict(d,amd_phase=snap.get("amd_phase")),"PRE_EXPANSION",now),image=image)
        # PASS delivery remains disabled until live evidence is validated.
    # Prune old unique briefing keys (dedup across workflow reruns).
    return output,{k:t for k,t in reserve.items() if datetime.fromisoformat(t)>=now-timedelta(days=7)}

def main():
    p=argparse.ArgumentParser();p.add_argument("step",choices=["plan","send"]);a=p.parse_args()
    token=os.getenv("TELEGRAM_BOT_TOKEN");chat=os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat: print("Telegram secrets unavailable; skip");return
    if a.step=="plan":
        msgs,res=make_plan(read_json(STATE_FILE,{}),read_json(DELIVERY,{}),datetime.now(timezone.utc))
        atomic(DELIVERY,res);atomic(PLAN,msgs);print("Planned",len(msgs));return
    msgs=read_json(PLAN,[])
    PLAN.unlink(missing_ok=True)
    for msg in msgs:
        try:
            path=OUT/(msg.get("image") or "")
            if msg.get("image") and path.is_file():
                with path.open("rb") as photo:
                    r=requests.post("https://api.telegram.org/bot"+token+"/sendPhoto",data={"chat_id":chat,"caption":msg["caption"]},files={"photo":photo},timeout=25)
            else:
                r=requests.post("https://api.telegram.org/bot"+token+"/sendMessage",json={"chat_id":chat,"text":msg["caption"]},timeout=15)
            if r.status_code!=200 or r.json().get("ok") is not True: raise ValueError("Rejected")
        except Exception:
            raise SystemExit("Telegram delivery failed/uncertain; no automatic retry.")
    print("Confirmed",len(msgs),"Telegram messages")

if __name__=="__main__":main()
