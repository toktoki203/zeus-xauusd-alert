"""Read-only hourly status for two existing engines; never changes trading state."""
import datetime as dt
import hashlib
import hmac
import json
import math
import os
import pathlib
import subprocess
import tempfile
import time
import urllib.request
import uuid

UTC = dt.timezone.utc
VN = dt.timezone(dt.timedelta(hours=7))
REPO = "toktoki203/zeus-xauusd-alert"

def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

def stamp(value):
    try:
        if finite(value):
            return dt.datetime.fromtimestamp(value / 1000, UTC)
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.astimezone(UTC) if parsed.tzinfo else None
    except (ValueError, TypeError, AttributeError, OverflowError):
        return None

def fresh(t, now, minutes):
    return bool(t and dt.timedelta(0) <= now-t <= dt.timedelta(minutes=minutes))

def at(t):
    return t.astimezone(VN).strftime("%d/%m %H:%M") if t else "—"

def px(n):
    return f"{n:,.2f}" if finite(n) else "—"

def clean(value, default="—"):
    return str(value or default).replace("\n", " ").replace("\r", " ")[:160]

def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=25) as r:
        result = json.load(r)
    if not isinstance(result, dict):
        raise ValueError("non-object response")
    return result

def ict_load(endpoint, token):
    ts = int(time.time()*1000)
    nonce = uuid.uuid4().hex
    m = f"ZEUS_ICT_STATUS_V1|{ts}|{nonce}".encode()
    sig = hmac.new(token.encode(), m, hashlib.sha256).hexdigest()
    d = post(endpoint, {"event":"HOURLY_STATUS_V1","sent_ms":ts,"nonce":nonce,"signature":sig})
    if d.get("status") != "ok" or d.get("schema") != "zeus-ict-hourly-v1":
        raise ValueError("ICT snapshot rejected")
    return d

def gh(*args):
    return subprocess.check_output(["gh", *args], stderr=subprocess.DEVNULL, timeout=60)

def quant_load():
    # Only an actual main-branch artifact produced by the existing radar.
    raw = json.loads(gh("api", "-X", "GET", f"repos/{REPO}/actions/artifacts",
                        "-f", "name=zeus-radar", "-f", "per_page=20"))
    candidates = [a for a in raw.get("artifacts", []) if a.get("name")=="zeus-radar"
                  and not a.get("expired") and (a.get("workflow_run") or {}).get("head_branch")=="main"]
    if not candidates:
        raise ValueError("no main radar artifact")
    a = max(candidates, key=lambda x: x["created_at"])
    rid = str(a["workflow_run"]["id"])
    with tempfile.TemporaryDirectory() as tmp:
        gh("run", "download", rid, "--repo", REPO, "--name", "zeus-radar", "--dir", tmp)
        state = json.loads((pathlib.Path(tmp)/"zeus_radar_state.json").read_text())
    return state

def ict_lines(i, now):
    t = stamp(i.get("closed_ms"))
    slot = stamp(i.get("scan_slot_ms"))
    gen = stamp(i.get("generated_ms"))
    if (i.get("source")!="TWELVE_DATA_XAU_USD" or not fresh(t,now,25) or not fresh(gen,now,3)
        or slot!=t or not finite(i.get("price"))):
        return ["⚪ ICT MASTER · WAIT / dữ liệu thiếu hoặc cũ", "Chưa xác nhận trạng thái nến hiện tại."], None
    status = clean(i.get("decision"),"WAIT")
    label = "WAIT" if status.startswith(("WAIT","TD_")) or status=="INIT" else status
    reasons = {"WAIT_NO_VSA":"Thiếu volume xác nhận VSA",
               "WAIT_CONTEXT":"Thiếu ngữ cảnh đa khung",
               "WAIT":"Chưa hội đủ sweep / MSS-CISD / FVG / retest"}
    return [f"🔹 ICT MASTER · {label}",
            f"M15 {at(t)} | Giá {px(i['price'])} | H4 {clean(i.get('htf'))}",
            reasons.get(status, "Trạng thái scanner: "+status),
            f"Setup: {clean(i.get('setup_stage'),'Chưa có')} | Theo dõi mô phỏng: {'Có' if i.get('research_trade_open') else 'Không'}"], t

def quant_lines(s, now):
    d = (s.get("assets") or {}).get("XAUUSD") or {}
    t = stamp(d.get("closed_at"))
    if (d.get("source")!="Twelve Data XAU/USD" or not fresh(t,now,45)
        or not fresh(stamp(s.get("updated_at")),now,45) or d.get("stale") or not finite(d.get("price"))):
        return ["⚪ QUANT 6.0 · WAIT / dữ liệu thiếu hoặc cũ", "Chưa xác nhận trạng thái nến hiện tại."], None
    gate = clean(d.get("execution_gate"),"WAIT") if d.get("execution_source_verified") is True else "WAIT"
    plan = d.get("v6_plan") or {}
    candidate = plan.get("setup_candidate") or {}
    ev = candidate.get("mc_ev_eff_r")
    active = d.get("v6_active") or {}
    reason = clean(d.get("reason"), "Chưa đạt cổng kiểm định")
    evtext = f" | MC EV {ev:+.3f}R" if finite(ev) else ""
    return [f"🔸 QUANT 6.0 · {gate}",
            f"M15 {at(t)} | Giá {px(d['price'])} | {clean(d.get('regime'))}",
            f"R_K {px(d.get('r_k'))} | Z20 {px(d.get('z20_model'))}{evtext}",
            reason,
            f"Theo dõi mô phỏng: {clean(active.get('state'),'Không')} (không phải khớp broker)"], t

def build_report(i,s,now):
    il,it = ict_lines(i,now)
    ql,qt = quant_lines(s,now)
    times = "Hai engine cùng nến M15." if it and qt and it==qt else "Hai engine có thể khác thời điểm nến; không đồng nhất giá."
    return "\n".join([f"📊 ZEUS | BÁO CÁO GIỜ {now.astimezone(VN):%d/%m %H:%M} GMT+7",
                     "XAU/USD · Twelve Data (không phải OANDA)", "", *il, "", *ql, "", times,
                     "Chỉ báo cáo trạng thái. Setup mới & quản trị lệnh báo riêng; không tự giao dịch."])

def telegram_call(token, method, body):
    response = post("https://api.telegram.org/bot"+token+"/"+method, body)
    if response.get("ok") is not True:
        raise ValueError("Telegram API rejected")
    return response["result"]

def main():
    now=dt.datetime.now(UTC)
    token=os.environ.get("TELEGRAM_BOT_TOKEN","")
    chat=os.environ.get("TELEGRAM_CHAT_ID","")
    endpoint=os.environ.get("ICT_ENDPOINT","")
    if not token or not chat.isdigit() or not endpoint.startswith("https://script.google.com/macros/s/"):
        raise SystemExit("Missing private configuration; no send")
    try:
        bot=telegram_call(token,"getMe",{})
        recipient=telegram_call(token,"getChat",{"chat_id":chat})
        if (bot.get("username","").lower()!="zeus_zc_quant_bot" or recipient.get("type")!="private"
            or str(recipient.get("id"))!=chat or str(recipient.get("username","")).lower()!="mrdonalday"):
            raise ValueError("verified private route required")
    except Exception:
        raise SystemExit("Private route failed; no send")
    try:
        i=ict_load(endpoint, token)
        print("ICT snapshot: authenticated")
    except Exception:
        i={}
        print("ICT snapshot: unavailable")
    try:
        s=quant_load()
        print("Quant snapshot: artifact loaded")
    except Exception:
        s={}
        print("Quant snapshot: unavailable")
    # Refresh clock after network reads for accurate age checks.
    now=dt.datetime.now(UTC)
    report=build_report(i,s,now)
    try:
        response=telegram_call(token,"sendMessage",{"chat_id":chat,"text":report})
        if str(response.get("chat",{}).get("id"))!=chat or response.get("from",{}).get("id")!=bot.get("id"):
            raise ValueError("reply identity mismatch")
        print("ZEUS_HOURLY_ACK message_id="+str(response["message_id"]))
    except Exception:
        raise SystemExit("Hourly delivery unconfirmed; do not blindly resend")

if __name__ == "__main__":
    main()
