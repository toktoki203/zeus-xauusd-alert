"""Legacy read-only report helpers; autonomous hourly delivery is disabled."""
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
from zeus_market_policy import BITGET_BTC_SOURCE, BITGET_BTC_BASIS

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

def five_fields(trend, reason, entry=None, sl=None, tp1=None, tp2=None):
    """Status only; missing/invalid levels never become a trade ticket."""
    return [f"Xu hướng: {clean(trend)}", f"Entry: {px(entry)}",
            f"Stoploss: {px(sl)}", f"TP1/2: {px(tp1)} / {px(tp2)}",
            f"Lý do vào lệnh: {clean(reason)}"]


def ict_lines(i, now):
    t = stamp(i.get("closed_ms"))
    slot = stamp(i.get("scan_slot_ms"))
    gen = stamp(i.get("generated_ms"))
    if (i.get("source")!="TWELVE_DATA_XAU_USD" or not fresh(t,now,25) or not fresh(gen,now,3)
        or slot!=t or not finite(i.get("price"))):
        return ["🔹 ICT MASTER · XAU/USD · M15", *five_fields("⚪ WAIT", "Dữ liệu thiếu hoặc cũ")], None
    status = clean(i.get("decision"),"WAIT")
    label = "WAIT" if status.startswith(("WAIT","TD_")) or status=="INIT" else status
    reasons = {"WAIT_NO_VSA":"Thiếu volume xác nhận VSA",
               "WAIT_CONTEXT":"Thiếu ngữ cảnh đa khung",
               "WAIT":"Chưa đủ sweep / MSS-CISD / FVG / retest"}
    reason=reasons.get(status,"Scanner: "+status)
    if i.get("research_trade_open"):
        reason+=" · đang theo dõi mô phỏng"
    return [f"🔹 ICT MASTER · XAU/USD · M15 {at(t)}",
            *five_fields(label+" / H4 "+clean(i.get("htf")),reason)], t


def quant_lines(s, now):
    d = (s.get("assets") or {}).get("XAUUSD") or {}
    t = stamp(d.get("closed_at"))
    if (d.get("source")!="Twelve Data XAU/USD" or not fresh(t,now,45)
        or not fresh(stamp(s.get("updated_at")),now,45) or d.get("stale") or not finite(d.get("price"))):
        return ["🔸 QUANT 6.0 · XAU/USD · M15", *five_fields("⚪ WAIT", "Dữ liệu thiếu hoặc cũ")], None
    gate = clean(d.get("execution_gate"),"WAIT") if d.get("execution_source_verified") is True else "WAIT"
    active = d.get("v6_active") or {}
    reason = clean(d.get("reason"), "Chưa đạt cổng kiểm định")
    reason=reason[:95]
    if active.get("state"):
        reason+=" · theo dõi "+clean(active.get("state"))+" (mô phỏng)"
    return [f"🔸 QUANT 6.0 · XAU/USD · M15 {at(t)}", *five_fields(gate,reason)], t


def btc_lines(s, now):
    """Read the existing v6.1 scan only: never fetch, register or execute a setup."""
    d = (s.get("assets") or {}).get("BTCUSD") or {}
    t = stamp(d.get("closed_at"))
    plan = d.get("v6_plan") or {}
    title = "🔶 QUANT 6.1 · BTCUSDT"
    if (d.get("source") != BITGET_BTC_SOURCE
        or d.get("data_mode") != "LIVE_API" or plan.get("version") != "6.1"
        or d.get("stale") is not False or not fresh(t, now, 45)
        or not fresh(stamp(s.get("updated_at")), now, 45)
        or not finite(d.get("price"))):
        return [title+" · M15/M30 · Bitget perp", *five_fields("⚪ WAIT", "Không có nến mới hợp lệ; không dùng nguồn thay thế")]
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
    reasons = {"BITGET_VOLUME_UNAVAILABLE":"Thiếu volume đủ điều kiện",
               "EARLY_TRAP_VETO_LONG":"Cảnh báo bẫy tăng: chặn Long",
               "WAIT_MSS_FVG":"Chờ MSS/FVG xác nhận",
               "BTC_RESEARCH_COST_EV_GATE":"Chưa đạt kiểm định R:R / chi phí / EV"}
    if no_volume:
        reason="Thiếu volume xác nhận; không kết luận fake pump"
    else:
        stages=[labels.get(x) for x in (m15,m30) if x in labels and x!="WAIT"]
        reason=" · ".join(dict.fromkeys(stages)) if stages else reasons.get(plan.get("block_reason"),"Chưa đủ điều kiện setup mới")
    active = d.get("v6_active") or {}
    fields={}
    # A current-feed tracker (not a fresh signal) can still be reported distinctly.
    if active.get("source_basis") == BITGET_BTC_BASIS and active.get("state") in ("PENDING","ACTIVE","SWING_HOLD"):
        values = [active.get(k) for k in ("entry","sl","tp1")]
        if all(finite(x) for x in values) and active.get("side") in ("BUY","SELL"):
            tracked={"PENDING":"CHỜ GIÁ VỀ ENTRY","ACTIVE":"ĐÃ CHẠM ENTRY","SWING_HOLD":"THEO DÕI SWING"}[active["state"]]
            research+=f" · {active['side']} {tracked} (mô phỏng)"
            fields={k:active.get(k) for k in ("entry","sl","tp1","tp2")}
    return [f"{title} · M15 {at(t)}/ảnh M30 · Bitget perp",
            *five_fields(research+" · thực thi WAIT",reason+" · không phải lệnh broker",**fields)]


def build_report(i,s,now):
    il,it = ict_lines(i,now)
    ql,qt = quant_lines(s,now)
    times = "cùng nến M15" if it and qt and it==qt else "mốc nến có thể khác nhau"
    return "\n".join([f"📊 ZEUS | {now.astimezone(VN):%d/%m %H:%M} VN · nghiên cứu đa nguồn · {times}", "", *il, "", *ql, "", *btc_lines(s,now)])


def telegram_call(token, method, body):
    response = post("https://api.telegram.org/bot"+token+"/"+method, body)
    if response.get("ok") is not True:
        raise ValueError("Telegram API rejected")
    return response["result"]

def btc_photo(s, now, docs=pathlib.Path("docs")):
    """Only use this run's successfully rendered Bitget M30 perpetual snapshot."""
    d = (s.get("assets") or {}).get("BTCUSD") or {}
    if (d.get("source") != BITGET_BTC_SOURCE
        or d.get("data_mode") != "LIVE_API" or d.get("stale") is not False
        or not fresh(stamp(d.get("closed_at")), now, 45)
        or not fresh(stamp(s.get("updated_at")), now, 45)
        or (d.get("v6_plan") or {}).get("version") != "6.1"
        or d.get("snapshot_timeframe") != "M30"
        or d.get("snapshot_image") != "snapshots/BTCUSD_amd_latest.png"):
        return None
    path = docs / "snapshots/BTCUSD_amd_latest.png"
    try:
        with path.open("rb") as handle:
            if handle.read(8) != b"\x89PNG\r\n\x1a\n":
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
        print("ZEUS_V61_HOURLY_SECTION_ACK BTCUSDT")
        print("ZEUS_V61_HOURLY_PHOTO_ACK message_id="+str(message_id))
        return
    response = telegram_call(token,"sendMessage",{"chat_id":chat,"text":report})
    message_id = checked_id(response,chat,bot)
    print("ZEUS_HOURLY_ACK message_id="+str(message_id))
    print("ZEUS_V61_HOURLY_SECTION_ACK BTCUSDT")
    if image is not None:
        response = telegram_photo(token,chat,image,
                                  "📈 QUANT 6.1 · BTCUSDT M30 · Plan điều kiện | Bitget perp · nghiên cứu",
                                  reply_id=message_id)
        photo_id = checked_id(response,chat,bot)
        print("ZEUS_V61_HOURLY_PHOTO_ACK message_id="+str(photo_id))
    else:
        print("ZEUS_V61_HOURLY_PHOTO_SKIPPED no fresh verified snapshot")

def main():
    """Legacy CLI stays callable but is deliberately non-sending.
    Autonomous status is centralized in zeus_notify.make_plan; retain report
    builders for local/mocked compatibility, never contact ICT or Telegram.
    """
    print("ZEUS_HOURLY_DISABLED — use consolidated zeus_notify briefing")

if __name__ == "__main__":
    main()
