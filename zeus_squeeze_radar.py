"""ZEUS Squeeze & Pre-News Anomaly Radar (research-only, closed candles only).

Detects conditions where a fast >= SWEEP_USD move (default 10 USD) is likely,
or has just happened, so users can avoid getting swept.

Linear coefficients (OLS on log-close of last N closed M15 bars):
  beta  : slope in USD/bar, t_beta : slope t-stat, r2 : fit quality
  bbw   : Bollinger width / Keltner width (TTM-style squeeze when < 1)
  comp  : short / long Parkinson range ratio (compression when < 0.7)
Quantum coefficients (heuristic, NOT proof of edge):
  T_up / T_dn : WKB tunneling probability of breaking the compression box,
                T = 1 / (1 + exp(2*gamma)), gamma = d/sigma * (1.20 -/+ 1.35*mu~)
  E_ratio     : kinetic / potential = |beta*n| / box_width
News windows are fixed UTC clock windows of typical US releases; they are NOT
a confirmed economic calendar (no calendar data is fabricated).
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

SWEEP_USD = 10.0
STATE_PATH = "data/squeeze_state.json"
# (hour, minute) UTC of common US high-impact release clocks
NEWS_CLOCKS_UTC = [(12, 30), (13, 30), (14, 0), (14, 45), (15, 0), (18, 0), (19, 0)]
PRE_NEWS_MIN = 45


def _parkinson(df: pd.DataFrame) -> float:
    if not len(df):
        return 0.0
    hi = df["high"].astype(float)
    lo = df["low"].astype(float)
    valid = (hi > 0) & (lo > 0) & (hi >= lo)
    if not valid.any():
        return 0.0
    hl = np.log(hi[valid] / lo[valid])
    return float(np.sqrt((hl ** 2).mean() / (4 * math.log(2))))


def linear_coeffs(m15: pd.DataFrame, n: int = 16) -> dict:
    c = m15["close"].astype(float).tail(n).to_numpy()
    x = np.arange(len(c), dtype=float)
    xm, cm = x.mean(), c.mean()
    sxx = ((x - xm) ** 2).sum()
    beta = float(((x - xm) * (c - cm)).sum() / sxx) if sxx > 0 else 0.0
    resid = c - (cm + beta * (x - xm))
    sst = float(((c - cm) ** 2).sum())
    r2 = 1.0 - float((resid ** 2).sum()) / sst if sst > 0 else 0.0
    se = math.sqrt(float((resid ** 2).sum()) / max(len(c) - 2, 1) / sxx) if sxx > 0 else 0.0
    t_beta = beta / se if se > 0 else 0.0

    close = m15["close"].astype(float)
    sd20 = float(close.tail(20).std(ddof=0))
    tr = pd.concat([
        m15["high"] - m15["low"],
        (m15["high"] - close.shift()).abs(),
        (m15["low"] - close.shift()).abs(),
    ], axis=1).max(axis=1)
    atr20 = float(tr.tail(20).mean())
    bbw = (2.0 * sd20) / (1.5 * atr20) if atr20 > 0 else 1.0
    s_long = _parkinson(m15.tail(96))
    comp = _parkinson(m15.tail(8)) / s_long if s_long > 0 else 1.0
    return {"beta": beta, "t_beta": t_beta, "r2": r2, "bbw": bbw, "comp": comp, "atr20": atr20}


def quantum_coeffs(m15: pd.DataFrame, lin: dict, box_n: int = 12) -> dict:
    box = m15.tail(box_n)
    hi, lo = float(box["high"].max()), float(box["low"].min())
    p = float(m15["close"].iloc[-1])
    sigma_1h = max(lin["atr20"] * 2.0, 1e-6)
    mu = float(np.clip(lin["beta"] * 4.0 / sigma_1h, -1.0, 1.0))  # drift per hour / sigma

    def tunnel(d: float, sign: int) -> float:
        g = (max(d, 0.0) / sigma_1h) * (1.20 - sign * 1.35 * mu)
        return 1.0 / (1.0 + math.exp(min(2.0 * g, 60.0)))

    width = max(hi - lo, 1e-6)
    return {
        "box_hi": hi, "box_lo": lo, "box_w": width,
        "T_up": tunnel(hi - p, +1), "T_dn": tunnel(p - lo, -1),
        "E_ratio": abs(lin["beta"] * box_n) / width,
    }


def detect_fast_move(m15: pd.DataFrame, bars: int = 3, usd: float = SWEEP_USD) -> dict | None:
    """Detect >= usd displacement/sweep within the last `bars` closed M15 bars."""
    w = m15.tail(bars)
    if len(w) < 1:
        return None
    hi, lo = float(w["high"].max()), float(w["low"].min())
    o, c = float(w["open"].iloc[0]), float(w["close"].iloc[-1])
    rng = hi - lo
    if rng < usd:
        return None
    body = c - o
    up_wick, dn_wick = hi - max(o, c), min(o, c) - lo
    if abs(body) >= 0.6 * rng:
        kind = "BULL_SQUEEZE" if body > 0 else "BEAR_SQUEEZE"
    elif dn_wick >= 0.5 * rng:
        kind = "SELL_SIDE_SWEEP"  # wick swept lows then closed back up
    elif up_wick >= 0.5 * rng:
        kind = "BUY_SIDE_SWEEP"
    else:
        kind = "WHIPSAW"
    return {"kind": kind, "range": rng, "body": body, "minutes": 15 * len(w)}


def news_window(now_utc: datetime) -> str | None:
    if now_utc.weekday() >= 5:
        return None
    mins = now_utc.hour * 60 + now_utc.minute
    for h, m in NEWS_CLOCKS_UTC:
        delta = h * 60 + m - mins
        if 0 <= delta <= PRE_NEWS_MIN:
            return f"{h:02d}:{m:02d} UTC (+{delta}m)"
    return None


def evaluate_squeeze_radar(m15_closed: pd.DataFrame, now_utc: datetime | None = None) -> dict:
    now_utc = now_utc or datetime.now(timezone.utc)
    if len(m15_closed) < 40:
        return {"level": "NONE", "reasons": [], "events": []}
    lin = linear_coeffs(m15_closed)
    qc = quantum_coeffs(m15_closed, lin)
    fast = detect_fast_move(m15_closed)
    nw = news_window(now_utc)

    reasons, score = [], 0
    squeeze_on = lin["bbw"] < 1.0 or lin["comp"] < 0.70
    if squeeze_on:
        score += 2
        reasons.append(f"Nén biến động (BB/KC={lin['bbw']:.2f}, comp={lin['comp']:.2f})")
    t_max = max(qc["T_up"], qc["T_dn"])
    if t_max >= 0.30:
        score += 1
        side = "TRÊN" if qc["T_up"] >= qc["T_dn"] else "DƯỚI"
        reasons.append(f"Xác suất xuyên hộp {side} {t_max:.0%}")
    if abs(lin["t_beta"]) >= 3.0 and lin["r2"] >= 0.6:
        score += 1
        reasons.append(f"Trend tuyến tính mạnh (β={lin['beta']:+.2f}$/nến, t={lin['t_beta']:+.1f}, R²={lin['r2']:.2f})")
    if nw:
        score += 2
        reasons.append(f"Trước khung tin Mỹ {nw}")
    if qc["box_w"] < SWEEP_USD and squeeze_on:
        reasons.append(f"Hộp {qc['box_w']:.1f}$ < {SWEEP_USD:.0f}$: SL trong hộp dễ bị quét")
    events = []
    if fast:
        score += 3
        events.append(fast)
        reasons.insert(0, f"⚡ {fast['kind']} {fast['range']:.1f}$ trong {fast['minutes']}p")

    level = "HIGH" if score >= 5 else "WATCH" if score >= 3 else "NONE"
    bias = "UP" if qc["T_up"] > qc["T_dn"] * 1.2 else "DOWN" if qc["T_dn"] > qc["T_up"] * 1.2 else "TWO_SIDED"
    return {"level": level, "score": score, "bias": bias, "reasons": reasons,
            "events": events, "linear": lin, "quantum": qc, "news": nw,
            "bar_time": str(m15_closed.iloc[-1].get("datetime", len(m15_closed)))}


def format_squeeze_alert(r: dict, symbol: str = "XAU/USD (Twelve Data research feed)") -> str:
    qc, lin = r["quantum"], r["linear"]
    icon = "🚨" if r["level"] == "HIGH" else "⚠️"
    lines = [f"{icon} <b>ZEUS SQUEEZE RADAR • {r['level']}</b> • {symbol}"]
    lines += [f"• {x}" for x in r["reasons"]]
    lines.append(f"• Hộp: <code>{qc['box_lo']:,.2f}</code>–<code>{qc['box_hi']:,.2f}</code> | Bias: <code>{r['bias']}</code>")
    lines.append(f"• Lượng tử: T↑={qc['T_up']:.0%} T↓={qc['T_dn']:.0%} E/V={qc['E_ratio']:.2f}")
    lines.append(f"• Tuyến tính: β={lin['beta']:+.2f} t={lin['t_beta']:+.1f} R²={lin['r2']:.2f}")
    lines.append("🛡 Tránh quét: không đặt Limit/SL trong hộp; SL ngoài biên ±1×ATR"
                 f" (~{lin['atr20']:.1f}$); chờ nến M15 đóng xác nhận sau break; giảm size trước tin.")
    lines.append("<i>Heuristic nghiên cứu, không phải lệnh. Không tự động giao dịch.</i>")
    return "\n".join(lines)


def should_alert(r: dict, state_path: str = STATE_PATH) -> bool:
    if r["level"] == "NONE":
        return False
    key = f"{r['bar_time']}|{r['level']}"
    try:
        with open(state_path) as f:
            if json.load(f).get("last") == key:
                return False
    except (OSError, ValueError):
        pass
    os.makedirs(os.path.dirname(state_path) or ".", exist_ok=True)
    with open(state_path, "w") as f:
        json.dump({"last": key}, f)
    return True
