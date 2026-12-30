"""
ZEUS Quant v6.0 — 4-State Lifecycle Tracker + Chronological M15 Replay + Swing Hold & Strong Bounce Exit
(0.01 lot Gold benchmark = 1 oz, cost $0.60/roundtrip; universal R-multiples across XAUUSD / BTCUSD / USTEC)

Lifecycle:
  1. PENDING (max 8 M15 bars = 2h; cancels if SL* broken before fill)
  2. ACTIVE (monitors SL* vs TP1 strictly on closed M15 bars in chronological order)
  3. TP1_HIT: Closes 40%, moves SL to BE + 0.10R, arms Strong Bounce Detector
  4. TP2_HIT / SWING_HOLD: Evaluates Wavelet ER & Candle Structure at TP2:
     - Weak momentum -> closes remaining 60% at TP2 (TP2_FULL_CLOSE)
     - Strong momentum -> closes 30% at TP2, holds 30% in SWING_HOLD (+1.40R lock -> 4-bar swing ±0.25 ATR trail)
  5. STRONG_BOUNCE_EXIT: Alerts 🚨 CẮT LỆNH NGAY if closed M15 prints >=50% counter-wick + EMA10 break or >=1.0 ATR reversal
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from quantum_models import _atr_series, _causal_wavelet_er, _ema_np

STATE_PATH = "data/active_setups.json"
VN = ZoneInfo("Asia/Ho_Chi_Minh")


def _atomic_write_json(path: str | Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".tmp", dir=p.parent)
    os.close(fd)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def load_active_setups(path: str = STATE_PATH) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return list(data.get("XAUUSD", []))
    except Exception:
        return []
    return []


def save_active_setups(setups: List[Dict[str, Any]], path: str = STATE_PATH) -> None:
    _atomic_write_json(path, setups)


def load_tracker_state(path: str | Path = STATE_PATH) -> Dict[str, List[Dict[str, Any]]]:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): list(v) for k, v in data.items() if isinstance(v, list)}
        if isinstance(data, list):
            return {"XAUUSD": data}
    except Exception:
        return {}
    return {}


def save_tracker_state(by_sym: Dict[str, List[Dict[str, Any]]], path: str | Path = STATE_PATH) -> None:
    _atomic_write_json(path, by_sym)


def _append_trade_csv(record: Dict[str, Any], daily_dir: str | Path) -> None:
    dd = Path(daily_dir)
    dd.mkdir(parents=True, exist_ok=True)
    day_key = record.get("day_vn") or "unknown"
    csv_path = dd / f"{day_key}_trade_log.csv"
    fieldnames = [
        "id",
        "symbol",
        "label",
        "side",
        "zone_tag",
        "regime",
        "opened_at",
        "filled_at",
        "closed_at",
        "entry",
        "orig_sl",
        "exit_price",
        "tp1",
        "tp2",
        "tp1_hit",
        "tp2_hit",
        "outcome",
        "pnl_r",
        "pnl_usd_001lot",
    ]
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({k: record.get(k) for k in fieldnames})


def _step_setup_bar(
    s: Dict[str, Any],
    bar_idx: int,
    bar_ts_iso: str,
    bar_time_vn: str,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    ema10_arr: np.ndarray,
    ema20_arr: np.ndarray,
    atr15_arr: np.ndarray,
    live_bar: Optional[pd.Series] = None,
) -> Tuple[bool, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Advance a single setup by one bar (strictly causal up to `bar_idx`).
    Returns (is_closed, event_dict_or_none, trade_record_or_none).
    """
    symbol = s.get("symbol", "XAUUSD")
    side = 1 if s["side"] == "BUY" else -1
    entry = float(s["entry"])
    sl = float(s["sl"])
    orig_sl = float(s.get("orig_sl", sl))
    tp1 = float(s["tp1"])
    tp2 = float(s["tp2"])
    risk = max(abs(entry - orig_sl), 0.1)
    state = s.get("state", "PENDING")
    tp1_hit = bool(s.get("tp1_hit", False))
    tp2_hit = bool(s.get("tp2_hit", False))
    locked_r = float(s.get("locked_r", 0.0))
    rem_w = float(s.get("rem_weight", 1.0))
    cost_r = float(s.get("cost_usd", 0.60 if symbol == "XAUUSD" else 0.0)) / risk if symbol == "XAUUSD" else 0.0

    o_last = float(opens[bar_idx])
    h_last = float(highs[bar_idx])
    l_last = float(lows[bar_idx])
    c_last = float(closes[bar_idx])
    ema10 = float(ema10_arr[bar_idx])
    ema20 = float(ema20_arr[bar_idx])
    atr15 = float(atr15_arr[bar_idx])
    _, er_now = _causal_wavelet_er(closes[: bar_idx + 1])

    hi_chk = max(h_last, float(live_bar["high"])) if live_bar is not None else h_last
    lo_chk = min(l_last, float(live_bar["low"])) if live_bar is not None else l_last

    event: Optional[Dict[str, Any]] = None
    record: Optional[Dict[str, Any]] = None
    just_filled = False
    closed = False

    def make_record(outcome: str, exit_px: float, tot_r: float) -> Dict[str, Any]:
        tot_usd = round(tot_r * risk, 2) if symbol == "XAUUSD" else round(tot_r * risk, 2)
        return {
            "id": s.get("id", f"{symbol}_{s.get('opened_at', '')}"),
            "symbol": symbol,
            "label": s.get("label", f"{symbol} {s['side']}"),
            "side": s["side"],
            "zone_tag": s.get("zone_tag", "EMA"),
            "regime": s.get("regime", ""),
            "opened_at": s.get("opened_at", ""),
            "filled_at": s.get("filled_at", ""),
            "closed_at": bar_time_vn,
            "day_vn": bar_time_vn[:10] if len(bar_time_vn) >= 10 else "",
            "entry": entry,
            "orig_sl": orig_sl,
            "exit_price": round(exit_px, 2),
            "tp1": tp1,
            "tp2": tp2,
            "tp1_hit": tp1_hit,
            "tp2_hit": tp2_hit,
            "outcome": outcome,
            "pnl_r": round(tot_r, 2),
            "pnl_usd_001lot": tot_usd if symbol == "XAUUSD" else None,
        }

    if state == "PENDING":
        s["checks"] = int(s.get("checks", 0)) + 1
        sl_breached = (side == 1 and lo_chk <= sl) or (side == -1 and hi_chk >= sl)
        entry_touched = lo_chk <= entry <= hi_chk
        if sl_breached:
            txt = f"🚫 <b>{s['label']}</b> ({entry:,.2f}): HỦY LỆNH — Phá SL* <code>{sl:,.2f}</code> trước khi khớp"
            event = {"event_id": f"{s.get('id','')}:CANCEL_SL", "symbol": symbol, "kind": "CANCEL_SL", "text": txt}
            closed = True
        elif entry_touched:
            s["state"] = "ACTIVE"
            s["filled_at"] = bar_time_vn
            state = "ACTIVE"
            just_filled = True
            txt = f"⚡ <b>{s['label']}</b>: ĐÃ KHỚP tại <code>{entry:,.2f}</code> (SL* <code>{sl:,.2f}</code> | TP1 <code>{tp1:,.2f}</code>)"
            event = {"event_id": f"{s.get('id','')}:FILLED", "symbol": symbol, "kind": "FILLED", "text": txt}
        elif s["checks"] >= 8:
            txt = f"⏳ <b>{s['label']}</b> ({entry:,.2f}): Hết thời gian chờ 2h — HỦY"
            event = {"event_id": f"{s.get('id','')}:EXPIRED", "symbol": symbol, "kind": "EXPIRED", "text": txt}
            closed = True

    if not closed and not just_filled and state in ("ACTIVE", "SWING_HOLD"):
        # 1. Conservative check: SL / Trailing SL first
        if (side == 1 and lo_chk <= sl) or (side == -1 and hi_chk >= sl):
            pnl_rem = (((sl - entry) * side) / risk) * rem_w
            tot_r = round(locked_r + pnl_rem - (cost_r if not tp1_hit else 0.0), 2)
            tot_usd = round(tot_r * risk, 2)
            outcome = "BE_TRAIL_HIT" if tp1_hit else "SL_HIT"
            tag = "🛡️ DỪNG TRAILING/BE" if tp1_hit else "❌ CHẠM SL*"
            usd_str = f" | <code>{tot_usd:+.2f}$</code>" if symbol == "XAUUSD" else ""
            txt = f"{tag} <b>{s['label']}</b>: Đóng tại <code>{sl:,.2f}</code> (<code>{tot_r:+.2f}R</code>{usd_str})"
            event = {"event_id": f"{s.get('id','')}:{outcome}", "symbol": symbol, "kind": outcome, "text": txt, "pnl_r": tot_r}
            record = make_record(outcome, sl, tot_r)
            closed = True

        # 2. Check TP1 -> Take 40% & move SL to BE + 0.10R
        if not closed and not tp1_hit and ((side == 1 and hi_chk >= tp1) or (side == -1 and lo_chk <= tp1)):
            tp1_hit = True
            tp1_r = abs(tp1 - entry) / risk
            locked_r += 0.40 * (tp1_r - cost_r)
            rem_w = 0.60
            sl = round(entry + side * (0.10 * risk), 2)
            s["tp1_hit"] = True
            s["locked_r"] = round(locked_r, 4)
            s["rem_weight"] = rem_w
            s["sl"] = sl
            txt = (
                f"🎯 <b>{s['label']}</b>: CHẠM TP1 <code>{tp1:,.2f}</code> — "
                f"Chốt 40% (+<code>{0.40 * tp1_r:.2f}R</code>), dời SL về BE+0.1R (<code>{sl:,.2f}</code>)"
            )
            event = {"event_id": f"{s.get('id','')}:TP1_HIT", "symbol": symbol, "kind": "TP1_HIT", "text": txt}

        # 3. Check TP2 -> Swing Hold Gate vs Full Close
        if not closed and tp1_hit and not tp2_hit and ((side == 1 and hi_chk >= tp2) or (side == -1 and lo_chk <= tp2)):
            tp2_hit = True
            tp2_r = abs(tp2 - entry) / risk
            rng = max(h_last - l_last, 1e-6)
            opp_wick = (h_last - max(o_last, c_last)) / rng if side == 1 else (min(o_last, c_last) - l_last) / rng
            swing_ok = (er_now >= 0.38) and (opp_wick < 0.45) and ((c_last > ema10) if side == 1 else (c_last < ema10))
            if not swing_ok:
                tot_r = round(locked_r + rem_w * (tp2_r - cost_r), 2)
                tot_usd = round(tot_r * risk, 2)
                usd_str = f" | <code>+{tot_usd:.2f}$</code>" if symbol == "XAUUSD" else ""
                txt = (
                    f"🏆 <b>{s['label']}</b>: CHẠM TP2 <code>{tp2:,.2f}</code> & CHỐT TOÀN BỘ "
                    f"(ER={er_now:.2f} → <code>+{tot_r:.2f}R</code>{usd_str})"
                )
                event = {"event_id": f"{s.get('id','')}:TP2_FULL_CLOSE", "symbol": symbol, "kind": "TP2_FULL_CLOSE", "text": txt, "pnl_r": tot_r}
                record = make_record("TP2_FULL_CLOSE", tp2, tot_r)
                closed = True
            else:
                s["state"] = "SWING_HOLD"
                s["tp2_hit"] = True
                locked_r += 0.30 * (tp2_r - cost_r)
                rem_w = 0.30
                lock_sl = round(entry + side * (1.40 * risk), 2)
                sl = max(sl, lock_sl) if side == 1 else min(sl, lock_sl)
                s["locked_r"] = round(locked_r, 4)
                s["rem_weight"] = rem_w
                s["sl"] = sl
                state = "SWING_HOLD"
                txt = (
                    f"🚀 <b>{s['label']}</b>: CHẠM TP2 <code>{tp2:,.2f}</code> & BẬT <b>SWING HOLD</b> "
                    f"(Chốt thêm 30%, giữ 30% gồng | ER={er_now:.2f} | Trail SL=<code>{sl:,.2f}</code>)"
                )
                event = {"event_id": f"{s.get('id','')}:SWING_HOLD", "symbol": symbol, "kind": "SWING_HOLD", "text": txt}

        # 4. Strong Bounce Reversal Exit on closed M15 candle (after TP1)
        if not closed and tp1_hit:
            rng = max(h_last - l_last, 1e-6)
            opp_wick = (h_last - max(o_last, c_last)) / rng if side == 1 else (min(o_last, c_last) - l_last) / rng
            opp_body = (o_last - c_last) if side == 1 else (c_last - o_last)
            cur_rem_r = ((c_last - entry) * side) / risk
            strong_bounce = (
                (opp_wick >= 0.50 and opp_body >= 0.25 * atr15 and ((c_last < ema10) if side == 1 else (c_last > ema10)))
                or (opp_body >= 1.00 * atr15 and ((c_last < ema20) if side == 1 else (c_last > ema20)))
            )
            if strong_bounce and cur_rem_r >= 0.65:
                tot_r = round(locked_r + (cur_rem_r - cost_r) * rem_w, 2)
                tot_usd = round(tot_r * risk, 2)
                usd_str = f" (<code>+{tot_usd:.2f}$</code>)" if symbol == "XAUUSD" else ""
                txt = (
                    f"🚨 <b>{s['label']} — CẮT LỆNH NGAY (BOUNCE ĐẢO CHIỀU CỰC MẠNH)</b>: "
                    f"Rút râu {opp_wick*100:.0f}% & gãy EMA tại <code>{c_last:,.2f}</code> → Chốt <code>+{tot_r:.2f}R</code>{usd_str}"
                )
                event = {"event_id": f"{s.get('id','')}:STRONG_BOUNCE_EXIT", "symbol": symbol, "kind": "STRONG_BOUNCE_EXIT", "text": txt, "pnl_r": tot_r}
                record = make_record("STRONG_BOUNCE_EXIT", c_last, tot_r)
                closed = True
            elif state == "SWING_HOLD":
                w_lo = max(0, bar_idx - 3)
                sw_trail = float(np.min(lows[w_lo : bar_idx + 1])) - 0.25 * atr15 if side == 1 else float(np.max(highs[w_lo : bar_idx + 1])) + 0.25 * atr15
                sw_trail = round(sw_trail, 2)
                if (side == 1 and sw_trail > sl) or (side == -1 and sw_trail < sl):
                    s["sl"] = sw_trail

    s["last_bar_iso"] = bar_ts_iso
    if event is not None:
        # Immutable scalar snapshot of the *actual* modeled transition. It is
        # retained even when the setup is subsequently removed or replaced.
        event["closed_at"] = bar_ts_iso
        event["event_setup"] = {k:s.get(k) for k in (
            "id", "symbol", "side", "state", "entry", "sl", "tp1", "tp2",
            "orig_sl", "zone_tag", "regime", "source_basis", "tp1_hit", "tp2_hit")}
    return closed, event, record


def update_symbol_setups_chrono(
    setups: List[Dict[str, Any]],
    m15_closed: pd.DataFrame,
    daily_dir: str | Path = "data/daily",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Chronologically replay ALL newly closed M15 bars since each setup's `last_bar_iso`
    so 30-minute workflows never miss intrabar fills / SL / TP1 / TP2 / Bounce exits.
    Strictly causal using only bars <= evaluated bar index.
    """
    if len(m15_closed) < 20 or not setups:
        return setups, []

    opens = m15_closed["open"].to_numpy(dtype=np.float64)
    highs = m15_closed["high"].to_numpy(dtype=np.float64)
    lows = m15_closed["low"].to_numpy(dtype=np.float64)
    closes = m15_closed["close"].to_numpy(dtype=np.float64)
    ema10_arr = _ema_np(closes, 10)
    atr15_arr = _atr_series(highs, lows, closes, 14)
    ema20_arr = _ema_np(closes, 20)
    idx_list = m15_closed.index

    remaining: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []

    for s in setups:
        s_copy = dict(s)
        last_iso = s_copy.get("last_bar_iso")
        if last_iso:
            last_ts = pd.Timestamp(last_iso)
            candidate_indices = [i for i, ts in enumerate(idx_list) if ts > last_ts]
        else:
            candidate_indices = [len(idx_list) - 1]

        if not candidate_indices:
            remaining.append(s_copy)
            continue

        closed = False
        for bar_idx in candidate_indices:
            bar_ts = idx_list[bar_idx]
            ts_vn = bar_ts.tz_convert(VN).strftime("%Y-%m-%d %H:%M") if bar_ts.tzinfo is not None else str(bar_ts)
            closed, ev, rec = _step_setup_bar(
                s_copy,
                bar_idx,
                bar_ts.isoformat(),
                ts_vn,
                opens,
                highs,
                lows,
                closes,
                ema10_arr,
                ema20_arr,
                atr15_arr,
            )
            if ev is not None:
                events.append(ev)
            if rec is not None and daily_dir is not None:
                _append_trade_csv(rec, daily_dir)
            if closed:
                break

        if not closed:
            remaining.append(s_copy)

    return remaining, events


def update_active_setups(
    setups: List[Dict[str, Any]],
    m15_closed: pd.DataFrame,
    m15_live: pd.Series | None,
    now_str: str,
) -> tuple[List[Dict[str, Any]], List[str]]:
    """
    Legacy single-bar evaluation API preserved for zeus_alert.py backwards compatibility.
    """
    if len(m15_closed) < 20:
        return setups, []

    opens = m15_closed["open"].to_numpy(dtype=np.float64)
    highs = m15_closed["high"].to_numpy(dtype=np.float64)
    lows = m15_closed["low"].to_numpy(dtype=np.float64)
    closes = m15_closed["close"].to_numpy(dtype=np.float64)
    ema10_arr = _ema_np(closes, 10)
    ema20_arr = _ema_np(closes, 20)
    atr15_arr = _atr_series(highs, lows, closes, 14)

    bar_idx = len(closes) - 1
    bar_iso = m15_closed.index[bar_idx].isoformat() if hasattr(m15_closed.index[bar_idx], "isoformat") else now_str

    remaining: List[Dict[str, Any]] = []
    updates: List[str] = []

    for s in setups:
        closed, ev, _ = _step_setup_bar(
            s,
            bar_idx,
            bar_iso,
            now_str,
            opens,
            highs,
            lows,
            closes,
            ema10_arr,
            ema20_arr,
            atr15_arr,
            live_bar=m15_live,
        )
        if ev is not None:
            updates.append(ev["text"])
        if not closed:
            remaining.append(s)

    return remaining, updates


def register_new_setups(
    existing: List[Dict[str, Any]],
    new_specs: List[Dict[str, Any]],
    max_active: int = 1,
    replace_pending_opposite: bool = True,
) -> List[Dict[str, Any]]:
    result = list(existing)
    for ns in new_specs:
        if replace_pending_opposite:
            result = [
                e for e in result
                if not (e.get("state") == "PENDING" and e.get("side") != ns.get("side"))
            ]
        if len(result) >= max_active:
            break
        thresh = max(3.0, 0.001 * float(ns["entry"]))
        dup = any(
            (e["side"] == ns["side"] and abs(float(e["entry"]) - float(ns["entry"])) < thresh)
            for e in result
        )
        if not dup:
            result.append(ns)
    return result
