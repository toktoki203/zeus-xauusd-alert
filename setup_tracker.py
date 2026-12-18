"""
ZEUS Quant v4.0 — Active Setup Lifecycle Tracker (0.01 lot = 1 oz standard)
Tracks PENDING -> FILLED -> TP1_BE (50% closed, SL moved to entry) -> TP2_WIN / SL_LOSS / INVALIDATED
Persists state in `data/active_setups.json`.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict, List

import pandas as pd

STATE_PATH = "data/active_setups.json"


def load_active_setups(path: str = STATE_PATH) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_active_setups(setups: List[Dict[str, Any]], path: str = STATE_PATH) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(setups, f, indent=2, ensure_ascii=False)


def update_active_setups(setups: List[Dict[str, Any]], m15_df: pd.DataFrame, now_str: str) -> tuple[List[Dict[str, Any]], List[str]]:
    """
    Check recent M15 candles (last 4 bars = 1h) against tracked setups.
    Returns (remaining_active_setups, status_update_lines_for_telegram).
    """
    recent = m15_df.tail(4)
    hi = float(recent["high"].max())
    lo = float(recent["low"].min())
    last_close = float(recent["close"].iloc[-1])

    remaining: List[Dict[str, Any]] = []
    updates: List[str] = []

    for s in setups:
        side = s["side"]
        entry = float(s["entry"])
        sl = float(s["sl"])
        tp1 = float(s["tp1"])
        tp2 = float(s["tp2"])
        inv = float(s["invalidation"])
        state = s.get("state", "PENDING")

        if state == "PENDING":
            # Check invalidation before fill
            if (side == "BUY" and last_close < inv) or (side == "SELL" and last_close > inv):
                updates.append(f"🚫 <b>{s['label']}</b> ({entry:,.2f}): HỦY VIEW (M15 đóng {last_close:,.2f})")
                continue
            # Check fill
            if (side == "BUY" and lo <= entry) or (side == "SELL" and hi >= entry):
                s["state"] = "FILLED"
                s["filled_at"] = now_str
                state = "FILLED"
                updates.append(f"⚡ <b>{s['label']}</b>: ĐÃ KHỚP tại <code>{entry:,.2f}</code> (0.01 lot)")

        if state == "FILLED":
            # Check SL first (conservative)
            if (side == "BUY" and lo <= sl) or (side == "SELL" and hi >= sl):
                pnl = -abs(entry - sl)
                updates.append(f"❌ <b>{s['label']}</b>: CHẠM SL <code>{sl:,.2f}</code> (<code>{pnl:+.2f}$</code> / 0.01 lot)")
                continue
            if (side == "BUY" and hi >= tp2) or (side == "SELL" and lo <= tp2):
                pnl = abs(tp2 - entry)
                updates.append(f"🏆 <b>{s['label']}</b>: FULL TP2 <code>{tp2:,.2f}</code> (<code>{pnl:+.2f}$</code> / 0.01 lot)")
                continue
            if (side == "BUY" and hi >= tp1) or (side == "SELL" and lo <= tp1):
                s["state"] = "TP1_BE"
                s["sl"] = entry  # Move SL to breakeven
                half_pnl = 0.5 * abs(tp1 - entry)
                updates.append(
                    f"🎯 <b>{s['label']}</b>: CHẠM TP1 <code>{tp1:,.2f}</code> (Chốt 50%: <code>{half_pnl:+.2f}$</code>, dời SL hòa vốn <code>{entry:,.2f}</code>)"
                )
                remaining.append(s)
                continue
            remaining.append(s)

        elif state == "TP1_BE":
            if (side == "BUY" and hi >= tp2) or (side == "SELL" and lo <= tp2):
                pnl = 0.5 * abs(tp1 - entry) + 0.5 * abs(tp2 - entry)
                updates.append(f"🏆 <b>{s['label']}</b>: CHẠM TP2 <code>{tp2:,.2f}</code> (Tổng: <code>{pnl:+.2f}$</code> / 0.01 lot)")
                continue
            if (side == "BUY" and lo <= sl) or (side == "SELL" and hi >= sl):
                pnl = 0.5 * abs(tp1 - entry)
                updates.append(f"🛡️ <b>{s['label']}</b>: DỪNG HÒA VỐN 50% còn lại (Lãi đã chốt: <code>{pnl:+.2f}$</code>)")
                continue
            remaining.append(s)

        else:
            remaining.append(s)

    return remaining, updates


def register_new_setups(
    existing: List[Dict[str, Any]],
    new_specs: List[Dict[str, Any]],
    max_active: int = 3,
) -> List[Dict[str, Any]]:
    """Register QC-passed setups (EV >= +1.5$) without duplicating nearby entries."""
    result = list(existing)
    for ns in new_specs:
        if len(result) >= max_active:
            break
        dup = any(
            (e["side"] == ns["side"] and abs(float(e["entry"]) - float(ns["entry"])) < 2.0)
            for e in result
        )
        if not dup:
            result.append(ns)
    return result
