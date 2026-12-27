"""Read-only hourly status and BTC plan image; never changes trading state."""
import datetime as dt
import hashlib
import hmac
import json
import math
import os
import pathlib
import time
import urllib.request
import uuid

UTC = dt.timezone.utc
VN = dt.timezone(dt.timedelta(hours=7))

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

def quant_load():
    if os.environ.get("SCAN_OK") != "true":
        raise ValueError("current radar scan did not complete")
    return json.loads(pathlib.Path("docs/zeus_radar_state.json").read_text())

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

def btc_lines(s, now):
    """Read the existing v6.1 scan only: never fetch, register or execute a setup."""
    d = (s.get("assets") or {}).get("BTCUSD") or {}
    t = stamp(d.get("closed_at"))
    plan = d.get("v6_plan") or {}
    title = "🔶 QUANT 6.1 · BTC/USD"
    if (d.get("source") != "Twelve Data BTC/USD spot (không phải perp)"
        or d.get("data_mode") != "ALTERNATE" or plan.get("version") != "6.1"
        or d.get("stale") is not False or not fresh(t, now, 45)
        or not fresh(stamp(s.get("updated_at")), now, 45)
        or not finite(d.get("price"))):
        return [title + " · WAIT",
                "Twelve Data spot: không có nến mới hợp lệ. Không dùng nguồn thay thế."]
    early = plan.get("early_reversal") or {}
    m15, m30 = early.get("M15"), early.get("M30")
    no_volume = not m15 or not m30 or "NO_VOLUME_OR_WARMUP" in (m15, m30)
    status = clean(plan.get("status"), "WAIT")
    labels = {"PUMP_WATCH":"PUMP WATCH", "EXHAUSTION":"ĐUỐI LỰC",
              "ARMED_SELL_WATCH":"CHỜ XÁC NHẬN SELL", "PUMP_FAIL":"PUMP FAIL",
              "MSS_FVG_CONFIRMED":"MSS/FVG · CHỜ RETEST", "WAIT":"WAIT",
              "NO_VOLUME_OR_WARMUP":"THIẾU VOLUME"}
    research = ("WAIT" if no_volume else
                "BUY (mô phỏng)" if status == "SIGNAL_BUY" else
                "SELL (mô phỏng)" if status == "SIGNAL_SELL" else
                "WATCH" if any(x in labels and x not in ("WAIT","NO_VOLUME_OR_WARMUP") for x in (m15,m30)) else "WAIT")
    lines = [f"{title} · {research}",
             f"M15 {at(t)} | Giá {px(d['price'])} | Twelve Data spot",
             f"M15 {labels.get(m15, 'N/A')} · M30 {labels.get(m30, 'N/A')}"]
    reasons = {"TWELVE_VOLUME_UNAVAILABLE":"Thiếu volume đủ điều kiện",
               "EARLY_TRAP_VETO_LONG":"Cảnh báo bẫy tăng: chặn Long",
               "WAIT_MSS_FVG":"Chờ MSS/FVG xác nhận",
               "BTC_RESEARCH_COST_EV_GATE":"Chưa đạt kiểm định R:R / chi phí / EV"}
    if no_volume:
        lines.append("Thiếu volume xác nhận; không kết luận fake pump.")
    elif research in ("WAIT", "WATCH"):
        lines.append(reasons.get(plan.get("block_reason"), "Chưa đủ điều kiện setup mới." ))
    active = d.get("v6_active") or {}
    # Only show actual current-feed tracker entries; never promote a candidate to broker fill.
    if active.get("source_basis") == "TWELVE_DATA:BTC/USD" and active.get("state") in ("PENDING","ACTIVE","SWING_HOLD"):
        fields = [active.get(k) for k in ("entry","sl","tp1","tp2")]
        if all(finite(x) for x in fields) and active.get("side") in ("BUY","SELL"):
            lines.append(f"Theo dõi mô phỏng: {active['side']} · {active['state']}")
            lines.append(f"Entry {px(fields[0])} | SL {px(fields[1])} | TP1 {px(fields[2])} | TP2 {px(fields[3])}")
    lines.append("Thực thi WAIT · OI chưa xác minh; không phải lệnh broker.")
    return lines

def build_report(i,s,now):
    il,it = ict_lines(i,now)
    ql,qt = quant_lines(s,now)
    times = "Hai engine cùng nến M15." if it and qt and it==qt else "Hai engine có thể khác thời điểm nến; không đồng nhất giá."
    return "\n".join([f"📊 ZEUS | BÁO CÁO GIỜ {now.astimezone(VN):%d/%m %H:%M} GMT+7",
                     "XAU/USD · Twelve Data (không phải OANDA)", "", *il, "", *ql, "", times, "", *btc_lines(s,now), "",
                     "Chỉ báo cáo trạng thái. Setup mới & quản trị lệnh báo riêng; không tự giao dịch."])

def telegram_call(token, method, body):
    response = post("https://api.telegram.org/bot"+token+"/"+method, body)
    if response.get("ok") is not True:
        raise ValueError("Telegram API rejected")
    return response["result"]

def btc_photo(s, now, docs=pathlib.Path("docs")):
    """Only use this run's successfully rendered M30 Twelve Data snapshot."""
    d = (s.get("assets") or {}).get("BTCUSD") or {}
    if (d.get("source") != "Twelve Data BTC/USD spot (không phải perp)"
        or d.get("data_mode") != "ALTERNATE" or d.get("stale") is not False
        or not fresh(stamp(d.get("closed_at")), now, 45)
        or not fresh(stamp(s.get("updated_at")), now, 45)
        or (d.get("v6_plan") or {}).get("version") != "6.1"
        or d.get("snapshot_timeframe") != "M30"
        or d.get("snapshot_image") != "snapshots/BTCUSD_amd_latest.png"):
        return None
    path = docs / "snapshots/BTCUSD_amd_latest.png"
    try:
        with path.open("rb") as handle:
            if handle.read(8) != b"\\x89PNG\\r\\n\\x1a\\n":
                return None
        return path
    except OSError:
        return None

def telegram_photo(token, chat, image, caption, reply_id=None):
    import requests
    payload = {"chat_id":chat,"caption":caption}
    if reply_id is not None:
        payload["reply_parameters"] = json.dumps({"message_id":reply_id})
    with image.open("rb") as photo:
        resp = requests.post("https://api.telegram.org/bot"+token+"/sendPhoto",
                             data=payload, files={"photo":photo}, timeout=25)
        result = resp.json()
    if resp.status_code != 200 or result.get("ok") is not True:
        raise ValueError("Telegram photo rejected")
    return result["result"]

def checked_id(response, chat, bot):
    if (str(response.get("chat",{}).get("id")) != chat
        or response.get("from",{}).get("id") != bot.get("id")
        or not isinstance(response.get("message_id"),int)):
        raise ValueError("reply identity mismatch")
    return response["message_id"]

def deliver_hourly(token, chat, bot, report, image):
    """One captioned photo when it fits; otherwise keep report intact with a linked photo.
    A failed/uncertain send is never retried inside the same reserved hour.
    """
    if image is not None and len(report.encode("utf-16-le")) // 2 <= 1024:
        response = telegram_photo(token,chat,image,report)
        message_id = checked_id(response,chat,bot)
        print("ZEUS_HOURLY_ACK message_id="+str(message_id))
        print("ZEUS_V61_HOURLY_SECTION_ACK BTC/USD")
        print("ZEUS_V61_HOURLY_PHOTO_ACK message_id="+str(message_id))
        return
    response = telegram_call(token,"sendMessage",{"chat_id":chat,"text":report})
    message_id = checked_id(response,chat,bot)
    print("ZEUS_HOURLY_ACK message_id="+str(message_id))
    print("ZEUS_V61_HOURLY_SECTION_ACK BTC/USD")
    if image is not None:
        response = telegram_photo(token,chat,image,
                                  "📈 QUANT 6.1 · BTC/USD M30 · Plan điều kiện | Twelve Data spot · nghiên cứu",
                                  reply_id=message_id)
        photo_id = checked_id(response,chat,bot)
        print("ZEUS_V61_HOURLY_PHOTO_ACK message_id="+str(photo_id))
    else:
        print("ZEUS_V61_HOURLY_PHOTO_SKIPPED no fresh verified snapshot")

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
        deliver_hourly(token,chat,bot,report,btc_photo(s,now))
    except Exception:
        raise SystemExit("Hourly delivery unconfirmed; do not blindly resend")

if __name__ == "__main__":
    main()
