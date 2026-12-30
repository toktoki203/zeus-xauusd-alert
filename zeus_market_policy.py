"""Source-locked research scope, conservative session clock and Forex fallback.

Use IANA clocks (DST-aware). NDX is a cash-index reference, not NQ or a CFD;
only regular 09:30-16:00 ET closes are scanned. WTI/USD is Twelve Data spot,
not a futures or broker USOIL quote. Gold/oil use a conservative 17-18 ET
research pause, and Forex uses the 17 ET week boundary. USD-market holidays
are a conservative no-scan policy for noncrypto, not a purported broker calendar.
Holiday dates from Nasdaq's official schedule, verified 2026-12-30:
https://www.nasdaq.com/market-activity/stock-market-holiday-schedule
Refresh the calendar for years beyond 2027 before enabling new noncrypto scans.
"""
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

CORE_SYMBOLS = ("XAUUSD", "BTCUSD", "USTEC", "USOIL")
FOREX_SYMBOLS = ("EURUSD", "GBPUSD", "USDJPY")
SYMBOLS = CORE_SYMBOLS + FOREX_SYMBOLS
SYMBOL_ALIASES = {"NASDAQ": "USTEC", "NDX": "USTEC", "BTCUSDT": "BTCUSD"}
TD = {"XAUUSD": "XAU/USD", "USTEC": "NDX", "USOIL": "WTI/USD",
      "EURUSD": "EUR/USD", "GBPUSD": "GBP/USD", "USDJPY": "USD/JPY"}
OKX_BTC_SOURCE = "OKX BTC-USDT-SWAP perpetual (trade candles)"
OKX_BTC_BASIS = "OKX:BTC-USDT-SWAP:TRADES"  # historical identity only
BITGET_BTC_SOURCE = "Bitget BTCUSDT USDT-FUTURES perpetual (trade candles)"
BITGET_BTC_BASIS = "BITGET:USDT-FUTURES:BTCUSDT:TRADES"
BITGET_BTC_INSTRUMENT = "BITGET:USDT-FUTURES:BTCUSDT"
NY = ZoneInfo("America/New_York")
UTC = timezone.utc
HOLIDAYS = frozenset({
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
})
EARLY_CLOSE = frozenset({"2026-11-27", "2026-12-24", "2027-11-26"})
TRACKED_STATES = frozenset({"PENDING", "ACTIVE", "SWING_HOLD"})

def canonical_symbol(symbol):
    sym = str(symbol).upper()
    return SYMBOL_ALIASES.get(sym, sym)

def display_symbol(symbol):
    return {"BTCUSD": "BTCUSDT (Bitget perp)", "USTEC": "NASDAQ/NDX",
            "USOIL": "USOIL/WTI-spot"}.get(symbol, symbol)

def source_label(symbol):
    return BITGET_BTC_SOURCE if symbol == "BTCUSD" else "Twelve Data " + TD[symbol]

def source_basis(symbol):
    return BITGET_BTC_BASIS if symbol == "BTCUSD" else "TWELVE_DATA:" + TD[symbol]

def _ny(now):
    if not isinstance(now, datetime) or now.tzinfo is None:
        raise ValueError("Timezone-aware clock required")
    return now.astimezone(NY)

def is_crypto_only(now):
    local = _ny(now)
    day, tod = local.weekday(), local.time()
    return day == 5 or (day == 4 and tod >= time(17)) or (day == 6 and tod < time(17))

def market_status(symbol, now):
    """Return research scan policy (OPEN/CLOSE_ONLY/MARKET_CLOSED/CALENDAR_UNVERIFIED).

    This is a conservative operational gate, never a promise of venue liquidity.
    A stale/no-feed expected-open source is separately handled by the engine.
    """
    sym = canonical_symbol(symbol)
    if sym not in SYMBOLS:
        raise ValueError("Unknown ZEUS symbol")
    local = _ny(now)
    if sym == "BTCUSD":
        return "OPEN", "24/7 Bitget BTCUSDT perpetual"
    if is_crypto_only(now):
        return "MARKET_CLOSED", "BTC-only weekend (NY Friday 17:00 – Sunday 17:00)"
    tod = local.time()
    if sym == "USTEC":
        if local.year not in (2026, 2027):
            return "CALENDAR_UNVERIFIED", "Refresh official Nasdaq holiday calendar"
        date = local.date().isoformat()
        closing = time(13) if date in EARLY_CLOSE else time(16)
        if date in HOLIDAYS:
            return "MARKET_CLOSED", "Nasdaq scheduled holiday"
        final=local.replace(hour=closing.hour,minute=closing.minute,second=0,microsecond=0)
        if local.weekday() < 5 and final<=local<=final+timedelta(minutes=20):
            if local<final+timedelta(seconds=45):
                return "MARKET_CLOSED", "NDX final M15 publication grace"
            return "CLOSE_ONLY", "NDX final regular-session bar; no new setup"
        if local.weekday() >= 5 or not (time(9, 30) <= tod < closing):
            return "MARKET_CLOSED", "NDX regular cash session only"
        if tod < time(9, 45, 45):
            return "MARKET_CLOSED", "NDX first closed M15 not yet available (45s publication grace)"
        return "OPEN", "NDX regular cash session"
    # Apply a conservative US-holiday overlay to noncrypto spot research.
    # Sunday's reopen is governed by the next session date.
    effective_date = local.date() + timedelta(days=1) if tod >= time(17) else local.date()
    if effective_date.year not in (2026, 2027):
        return "CALENDAR_UNVERIFIED", "Refresh holiday research overlay"
    if effective_date.isoformat() in HOLIDAYS:
        return "MARKET_CLOSED", "Conservative noncrypto research holiday overlay"
    if sym in ("XAUUSD", "USOIL") and time(17) <= tod < time(18, 15, 45):
        if local.weekday()<4 and time(17,0,45)<=tod<=time(17,20):
            return "CLOSE_ONLY", "Metal/oil last bar before research pause; no new setup"
        return "MARKET_CLOSED", "Metal/oil research pause + first closed M15 publication grace"
    if local.weekday() == 6 and tod < time(17, 15, 45):
        return "MARKET_CLOSED", "First closed M15 after week reopen not available"
    return "OPEN", "Spot research window; provider entitlement/freshness required"

def session_open(symbol, now):
    return market_status(symbol, now)[0] in ("OPEN","CLOSE_ONLY")

def final_close(symbol, now):
    """Expected latest bar end at a CLOSE_ONLY observation."""
    now=_ny(now)
    closing=time(13) if symbol=="USTEC" and now.date().isoformat() in EARLY_CLOSE else time(16) if symbol=="USTEC" else time(17)
    return now.replace(hour=closing.hour,minute=closing.minute,second=0,microsecond=0).astimezone(UTC)

def research_bar_allowed(symbol, closed_at):
    """Historical filter: no tracker/feature calculations on excluded sessions.

    Provider spot aggregates may have weekend/maintenance quotes even though
    the scanner intentionally does not trade/research those windows.
    """
    sym=canonical_symbol(symbol)
    if sym == "BTCUSD": return True
    close=_ny(closed_at)
    opened=close-timedelta(minutes=15)
    if is_crypto_only(opened):
        return False
    if sym=="USTEC":
        day=close.date().isoformat()
        closing=time(13) if day in EARLY_CLOSE else time(16)
        return (close.year in (2026,2027) and day not in HOLIDAYS and
                close.weekday()<5 and opened.date()==close.date() and
                opened.time()>=time(9,30) and close.time()<=closing)
    # Session date of the bar itself (not the next cycle's clock).
    sd=opened.date()+timedelta(days=1) if opened.time()>=time(17) else opened.date()
    if sd.year not in (2026,2027) or sd.isoformat() in HOLIDAYS:
        return False
    if sym in ("XAUUSD","USOIL") and time(17)<=opened.time()<time(18):
        return False
    return True

def forex_window(now):
    """Only liquid Asia, London or NY local business-session windows."""
    if is_crypto_only(now):
        return False
    local = _ny(now)
    effective_date = local.date() + timedelta(days=1) if local.time() >= time(17) else local.date()
    if effective_date.year not in (2026, 2027) or effective_date.isoformat() in HOLIDAYS:
        return False
    for city, start, end in (("Asia/Tokyo", time(9), time(18)),
                             ("Europe/London", time(8), time(17)),
                             ("America/New_York", time(8), time(17))):
        dt = now.astimezone(ZoneInfo(city))
        if dt.weekday() < 5 and start <= dt.time() < end:
            return True
    return False

def _tracker_active(tracker):
    if not isinstance(tracker, dict):
        return True  # malformed tracker: fail closed
    for key, entries in tracker.items():
        if not any(key == s or key == s + "_LEGACY_FEED" for s in CORE_SYMBOLS):
            continue
        if not isinstance(entries, list):
            return True
        for entry in entries:
            if not isinstance(entry, dict):
                return True
            # Legacy unlabelled states are unresolved, not flat.
            if entry.get("state") in TRACKED_STATES or entry.get("state") is None:
                return True
    return False

def fallback_status(assets, prior_tracker, tracker, now):
    """Return (allow, reason); no data is not equivalent to no setup.

    All four cores must be accounted for; known scheduled closure is not a
    feed outage. At least one actual fresh core, no unresolved position in
    either pre- or post-scan tracker, and no newly eligible research setup.
    """
    if not forex_window(now):
        return False, "OUTSIDE_FOREX_SESSION"
    if _tracker_active(prior_tracker) or _tracker_active(tracker):
        return False, "CORE_TRACKER_OR_LEGACY_ACTIVE"
    fresh = 0
    for sym in CORE_SYMBOLS:
        d = assets.get(sym) or {}
        if d.get("data_mode") == "MARKET_CLOSED":
            continue
        if (d.get("stale") is not False or d.get("data_mode") not in ("ALTERNATE", "LIVE_API")
                or d.get("source") != source_label(sym)):
            return False, "CORE_FEED_NOT_VERIFIED"
        fresh += 1
        plan = d.get("v6_plan") or {}
        if not isinstance(plan,dict) or not plan.get("status") or plan.get("status")=="INSUFFICIENT_H1":
            return False, "CORE_DECISION_NOT_VERIFIED"
        active = d.get("v6_active") or {}
        if active.get("state") in TRACKED_STATES or plan.get("setup_candidate") or str(d.get("action_gate")).startswith("PASS"):
            return False, "CORE_SETUP_PRESENT"
    return (True, "CORE_FLAT") if fresh else (False, "NO_FRESH_CORE")
