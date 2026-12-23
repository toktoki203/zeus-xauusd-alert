import argparse
import csv
import json
import os
import math
import time
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import requests

from amd_chart import render_amd_snapshot
from quantum_models import evaluate_quantum_state
from setup_tracker import load_active_setups, save_active_setups, update_active_setups, register_new_setups
from zeus_squeeze_radar import evaluate_squeeze_radar, format_squeeze_alert, should_alert

VN_TZ = timezone(timedelta(hours=7))


def fetch_twelvedata(symbol: str, interval: str, outputsize: int, api_key: str) -> pd.DataFrame:
    """Fetch OHLC candles from Twelve Data (free tier: 800 req/day)."""
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": api_key,
        "timezone": "UTC",
    }
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    data = r.json()
    if "values" not in data:
        raise RuntimeError(f"Twelve Data error ({interval}): {data.get('message', data)}")
    df = pd.DataFrame(data["values"])
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df.sort_values("datetime").reset_index(drop=True)


def fetch_yfinance(ticker: str, interval: str, period: str) -> pd.DataFrame:
    """Fallback using Yahoo Finance v8 Chart API (GC=F proxy; no API key required)."""
    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval={interval}&range={period}"
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        r.raise_for_status()
        payload = r.json()["chart"]["result"][0]
        ts = payload["timestamp"]
        q = payload["indicators"]["quote"][0]
        rows = []
        for i, t_sec in enumerate(ts):
            o, h, l, c = q["open"][i], q["high"][i], q["low"][i], q["close"][i]
            if None in (o, h, l, c):
                continue
            rows.append({
                "datetime": datetime.fromtimestamp(t_sec, tz=timezone.utc).replace(tzinfo=None),
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
            })
        if rows:
            return pd.DataFrame(rows)
    except Exception:
        pass

    import yfinance as yf
    df = yf.download(ticker, interval=interval, period=period, progress=False, auto_adjust=False)
    if df.empty:
        raise RuntimeError(f"yfinance empty data for {ticker} {interval}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close"})
    return df[["open", "high", "low", "close"]].dropna().reset_index()


def get_candles():
    td_key = os.getenv("TWELVEDATA_API_KEY", "").strip()
    if td_key:
        m15 = fetch_twelvedata("XAU/USD", "15min", 250, td_key)
        h1 = fetch_twelvedata("XAU/USD", "1h", 250, td_key)
        h4 = fetch_twelvedata("XAU/USD", "4h", 250, td_key)
        source_label = "XAU/USD Spot"
    else:
        m15 = fetch_yfinance("GC=F", "15m", "10d")
        h1 = fetch_yfinance("GC=F", "1h", "30d")
        h4_raw = fetch_yfinance("GC=F", "1h", "60d")
        h4 = (
            h4_raw.set_index(h4_raw.columns[0])
            .resample("4h")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
            .dropna()
            .reset_index()
        )
        source_label = "GC=F Proxy"
    return m15, h1, h4, source_label


def calc_rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return float((100 - (100 / (1 + rs))).iloc[-1])


def calc_adx(df: pd.DataFrame, period: int = 14) -> float:
    high, low, close = df["high"], df["low"], df["close"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr = pd.concat(
        [high - low, (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return float(dx.ewm(alpha=1 / period, adjust=False).mean().iloc[-1])


def calc_wma(series: pd.Series, period: int) -> pd.Series:
    weights = np.arange(1, period + 1, dtype=float)
    return series.rolling(period).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)


def calc_hull_ma(close: pd.Series, period: int = 9) -> float:
    half = max(1, period // 2)
    sqrt_p = max(1, int(round(math.sqrt(period))))
    raw = 2 * calc_wma(close, half) - calc_wma(close, period)
    return float(calc_wma(raw, sqrt_p).iloc[-1])


def calc_kijun(df: pd.DataFrame, period: int = 26) -> float:
    high_max = df["high"].rolling(period).max().iloc[-1]
    low_min = df["low"].rolling(period).min().iloc[-1]
    return float((high_max + low_min) / 2.0)


def calc_williams_r(df: pd.DataFrame, period: int = 14) -> float:
    hh = df["high"].rolling(period).max().iloc[-1]
    ll = df["low"].rolling(period).min().iloc[-1]
    c = df["close"].iloc[-1]
    return float(-100.0 * (hh - c) / (hh - ll)) if hh > ll else -50.0


def calc_fib_pivots(h1_df: pd.DataFrame) -> dict:
    """Compute prior 24h session Fibonacci Pivots (P, R1, S1)."""
    prev = h1_df.iloc[-48:-24] if len(h1_df) >= 48 else h1_df.iloc[:-1]
    h = float(prev["high"].max())
    l = float(prev["low"].min())
    c = float(prev["close"].iloc[-1])
    p = (h + l + c) / 3.0
    rng = h - l
    return {
        "P": p,
        "R1": p + 0.382 * rng,
        "S1": p - 0.382 * rng,
        "R2": p + 0.618 * rng,
        "S2": p - 0.618 * rng,
    }


def analyze_tf(df: pd.DataFrame) -> dict:
    c = df["close"]
    ema10 = float(c.ewm(span=10, adjust=False).mean().iloc[-1])
    ema20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
    ema200 = float(c.ewm(span=200, adjust=False).mean().iloc[-1])
    sma20 = float(c.rolling(20).mean().iloc[-1])
    std20 = float(c.rolling(20).std().iloc[-1])
    hull9 = calc_hull_ma(c, 9)
    kijun = calc_kijun(df, 26)
    wr14 = calc_williams_r(df, 14)
    macd = float((c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()).iloc[-1])
    price = float(c.iloc[-1])

    z20 = (price - sma20) / std20 if std20 > 0 else 0.0
    rsi = calc_rsi(c, 14)
    adx = calc_adx(df, 14)

    net_change = abs(float(c.iloc[-1] - c.iloc[-11]))
    sum_changes = float(c.diff().abs().iloc[-10:].sum())
    er10 = net_change / sum_changes if sum_changes > 0 else 0.0

    ma_list = [hull9, ema10, ema20, sma20, ema50, ema200, kijun]
    bull_votes = sum(price > ma for ma in ma_list)
    if bull_votes >= 5:
        bias, icon = "MUA", "🟢"
    elif bull_votes <= 2:
        bias, icon = "BÁN", "🔴"
    else:
        bias, icon = "TRUNG LẬP", "⚪"

    # Causal Momentum Velocity (v_t) & Acceleration (a_t) on EMA5
    ema5 = c.ewm(span=5, adjust=False).mean()
    v_series = (ema5 - ema5.shift(3)) / 3.0
    a_series = (v_series - v_series.shift(3)) / 3.0
    vel = float(v_series.iloc[-1]) if not pd.isna(v_series.iloc[-1]) else 0.0
    accel = float(a_series.iloc[-1]) if not pd.isna(a_series.iloc[-1]) else 0.0
    decel = (vel > 0 and accel < 0) or (vel < 0 and accel > 0)

    return {
        "price": price,
        "ema10": ema10,
        "ema20": ema20,
        "ema50": ema50,
        "ema200": ema200,
        "sma20": sma20,
        "hull9": hull9,
        "kijun": kijun,
        "wr14": wr14,
        "macd": macd,
        "z20": z20,
        "rsi": rsi,
        "adx": adx,
        "er10": er10,
        "ema_spread": ema10 - ema20,
        "vel": vel,
        "accel": accel,
        "decel": decel,
        "bias": bias,
        "icon": icon,
        "bull_votes": bull_votes,
    }


def parkinson_vol(df: pd.DataFrame, window: int) -> float:
    hl = np.log(df["high"] / df["low"]).replace([np.inf, -np.inf], np.nan).dropna()
    var = (hl.tail(window) ** 2).mean() / (4 * math.log(2))
    return float(math.sqrt(max(var, 0.0)) * df["close"].iloc[-1])


def get_htf_gate(h1: dict, h4: dict) -> str:
    """ZEUS Quant v2.1 HTF Gate: block counter-trend signals when H1 trend is active."""
    if h1["bias"] == "MUA" and h1["adx"] >= 22.0 and h1["macd"] > 0:
        return "LONG_ONLY"
    if h1["bias"] == "BÁN" and h1["adx"] >= 22.0 and h1["macd"] < 0:
        return "SHORT_ONLY"
    if h1["bias"] == "MUA" and h4["bias"] == "MUA":
        return "LONG_ONLY"
    if h1["bias"] == "BÁN" and h4["bias"] == "BÁN":
        return "SHORT_ONLY"
    return "NEUTRAL"


def solve_quantum_well(p0: float, sigma_1h: float, m15: dict, h1: dict, h4: dict, pivots: dict) -> dict:
    """Solve 1D Time-Independent Schrodinger Equation + WKB Tunneling (pure NumPy)."""
    eq_levels = [
        m15["ema10"], m15["ema20"], m15["ema50"], m15["kijun"],
        h1["ema10"], h1["ema20"], h1["ema50"], h1["ema200"],
    ]
    x0 = float(np.median(eq_levels))

    half_span = max(32.0, 4.2 * sigma_1h)
    x = np.linspace(x0 - half_span, x0 + half_span, 241)
    dx = float(x[1] - x[0])

    # HTF-weighted potential tilt (H1+H4 carry 70% weight)
    score = 0.30 * (m15["bull_votes"] - 3.5) + 0.45 * (h1["bull_votes"] - 3.5) + 0.25 * (h4["bull_votes"] - 3.5)
    tilt = float(np.clip(-0.025 * score, -0.08, 0.08))

    up_candidates = [v for v in [m15["kijun"], h4["kijun"], h4["ema20"], pivots["R1"], x0 + 1.1 * sigma_1h] if v > p0 + 1.5]
    dn_candidates = [v for v in [pivots["S1"], h1["kijun"], pivots["P"], h1["ema200"], x0 - 1.3 * sigma_1h] if v < p0 - 1.5]
    up_wall = float(min(up_candidates)) if up_candidates else p0 + 1.0 * sigma_1h
    dn_wall = float(max(dn_candidates)) if dn_candidates else p0 - 1.2 * sigma_1h

    V_harmonic = 0.5 * ((x - x0) / sigma_1h) ** 2
    V_tilt = tilt * (x - x0) / sigma_1h
    V_up = 1.25 * np.exp(-0.5 * ((x - up_wall) / max(2.0, 0.28 * sigma_1h)) ** 2)
    V_dn = 1.20 * np.exp(-0.5 * ((x - dn_wall) / max(2.2, 0.30 * sigma_1h)) ** 2)
    V = V_harmonic + V_tilt + V_up + V_dn

    t_hop = 0.5 * ((sigma_1h / dx) ** 2)
    H = np.diag(2.0 * t_hop + V) + np.diag(-t_hop * np.ones(len(x) - 1), 1) + np.diag(-t_hop * np.ones(len(x) - 1), -1)
    eigvals, eigvecs = np.linalg.eigh(H)

    e4 = eigvals[:4]
    probs = [(eigvecs[:, n] ** 2) / (np.sum(eigvecs[:, n] ** 2) * dx) for n in range(4)]

    t_eff = float(np.clip(h1["adx"] / 20.0, 0.70, 1.45))
    weights = np.exp(-(e4 - e4[0]) / t_eff)
    weights /= np.sum(weights)

    rho = sum(weights[n] * probs[n] for n in range(4))
    e_x = float(np.sum(x * rho) * dx)
    delta_x = float(np.sqrt(np.sum(((x - e_x) ** 2) * rho) * dx))
    e_eff = float(np.sum(weights * e4))

    peak_n0 = float(x[np.argmax(probs[0])])
    node_dn_n1 = float(x[x < x0][np.argmax(probs[1][x < x0])])
    node_up_n1 = float(x[x > x0][np.argmax(probs[1][x > x0])])

    def wkb(start_x: float, end_x: float):
        m = (x >= min(start_x, end_x)) & (x <= max(start_x, end_x))
        diff = np.maximum(V[m] - e_eff, 0.0)
        kappa = np.sqrt(2.0 * diff) / sigma_1h
        gamma = float(np.trapezoid(kappa, x[m])) if hasattr(np, "trapezoid") else float(np.trapz(kappa, x[m]))
        t_prob = float(np.exp(-2.0 * gamma))
        return t_prob * 100.0, (1.0 - t_prob) * 100.0

    t_up, r_up = wkb(max(p0, x0), up_wall + 0.5 * sigma_1h)
    t_dn, r_dn = wkb(dn_wall - 0.5 * sigma_1h, min(p0, x0))

    return {
        "x0": x0,
        "e_x": e_x,
        "delta_x": delta_x,
        "peak_n0": peak_n0,
        "node_dn_n1": node_dn_n1,
        "node_up_n1": node_up_n1,
        "w0": float(weights[0] * 100.0),
        "w1": float(weights[1] * 100.0),
        "t_up": t_up,
        "r_up": r_up,
        "t_dn": t_dn,
        "r_dn": r_dn,
        "up_wall": up_wall,
        "dn_wall": dn_wall,
        "sl_up_anti": round(max(node_up_n1, up_wall) + 1.8, 2),
        "sl_dn_anti": round(min(node_dn_n1, dn_wall) - 1.8, 2),
    }


def simulate_paths(
    p0: float, eq: float, sigma_m15: float, mu_m15: float, w_trend: float, regime: str = "COMPRESSION", verdict: str = "WAIT"
) -> np.ndarray:
    """
    ZEUS Quant v6.0 — Jump-Diffusion Student-t (nu=4.5, 30,000 paths):
      - LONG_CONFIRMED / SHORT_CONFIRMED: Pure scattering wavepacket aligned with Quantum-SMC direction (zero OU pull-back).
      - COMPRESSION / WAIT: Mild OU well (theta=0.08) around equilibrium.
    """
    rng = np.random.default_rng(42)
    n_paths = 30000
    t_mins = 240
    dt_bar = 1.0 / 15.0
    theta_ou = 0.08

    df_t = 4.5
    t_scale = math.sqrt((df_t - 2.0) / df_t)
    z = rng.standard_t(df_t, size=(n_paths, t_mins)) * t_scale

    jump_mask = rng.random((n_paths, t_mins)) < 0.0002
    jump_sizes = rng.normal(0.0, sigma_m15 * 0.9, size=(n_paths, t_mins)) * jump_mask

    paths = np.zeros((n_paths, t_mins + 1))
    paths[:, 0] = p0

    if verdict in ("LONG_CONFIRMED", "SHORT_CONFIRMED"):
        vg = max(abs(mu_m15), 0.25) * (1.0 if verdict == "LONG_CONFIRMED" else -1.0)
        for t in range(t_mins):
            paths[:, t + 1] = paths[:, t] + vg * dt_bar + sigma_m15 * math.sqrt(dt_bar) * z[:, t] + jump_sizes[:, t]
    else:
        n_trend = int(n_paths * w_trend)
        for t in range(t_mins):
            paths[:n_trend, t + 1] = (
                paths[:n_trend, t] + mu_m15 * dt_bar + sigma_m15 * math.sqrt(dt_bar) * z[:n_trend, t] + jump_sizes[:n_trend, t]
            )
            paths[n_trend:, t + 1] = (
                paths[n_trend:, t]
                + theta_ou * (eq - paths[n_trend:, t]) * dt_bar
                + sigma_m15 * math.sqrt(dt_bar) * z[n_trend:, t]
                + jump_sizes[n_trend:, t]
            )
    return paths


def evaluate_barrier(paths: np.ndarray, side: str, entry: float, sl: float, tp: float, fill_window: int = 90, cost: float = 0.60) -> dict:
    n_paths = paths.shape[0]
    n_filled = tp_hits = sl_hits = 0
    r_tp = abs(tp - entry)
    r_sl = max(abs(entry - sl), 0.1)
    pnls = []

    for i in range(n_paths):
        path = paths[i]
        fills = np.where(path[: fill_window + 1] <= entry)[0] if side == "BUY" else np.where(path[: fill_window + 1] >= entry)[0]
        if len(fills) == 0:
            continue
        sub = path[fills[0] :]
        n_filled += 1
        tp_idx = np.where(sub >= tp)[0] if side == "BUY" else np.where(sub <= tp)[0]
        sl_idx = np.where(sub <= sl)[0] if side == "BUY" else np.where(sub >= sl)[0]
        t_tp = tp_idx[0] if len(tp_idx) > 0 else 999999
        t_sl = sl_idx[0] if len(sl_idx) > 0 else 999999
        if t_tp < t_sl and t_tp < 999999:
            tp_hits += 1
            pnls.append(r_tp - cost)
        elif t_sl < t_tp and t_sl < 999999:
            sl_hits += 1
            pnls.append(-r_sl - cost)
        else:
            time_pnl = (sub[-1] - entry) if side == "BUY" else (entry - sub[-1])
            pnls.append(time_pnl - cost)

    fill_ratio = n_filled / n_paths
    if n_filled == 0:
        return {"fill": 0.0, "p_tp": 0.0, "p_sl": 0.0, "ev_usd": 0.0, "eff_ev": 0.0, "ev_lcb": -99.0, "ev_r": 0.0, "eff_ev_r": 0.0}

    arr = np.array(pnls, dtype=np.float64)
    ev_usd = float(np.mean(arr))
    se_ev = float(np.std(arr, ddof=1) / math.sqrt(n_filled)) if n_filled > 1 else 0.0
    ev_lcb = ev_usd - 1.645 * se_ev
    eff_ev = ev_usd * fill_ratio
    return {
        "fill": fill_ratio * 100,
        "p_tp": (tp_hits / n_filled) * 100,
        "p_sl": (sl_hits / n_filled) * 100,
        "ev_usd": ev_usd,
        "eff_ev": eff_ev,
        "ev_lcb": ev_lcb,
        "ev_r": ev_usd / r_sl,
        "eff_ev_r": eff_ev / r_sl,
    }


def calc_wkb_reject(risk: float, sigma_1h: float) -> float:
    gamma = (risk / max(sigma_1h, 1e-6)) * 1.15
    return float(1.0 - 1.0 / (1.0 + math.exp(min(2.0 * gamma, 10.0))))


def build_scenarios(
    paths: np.ndarray, p0: float, sigma_m15: float, m15: dict, h1: dict, h4: dict, q: dict, qm: dict
) -> tuple[str, str, bool, list[dict], dict | None]:
    """
    ZEUS Quant v6.0 — Quantum-SMC Pro (Backtest-verified across XAU, BTC, ETH, NASDAQ):
      - Eliminates blind BOUND_REV mean-reversion knife-catching
      - Combines SWEEP_MSB_RECLAIM + QUANTUM_EXPANSION (Wall-Break / VR2+Hurst / Wavelet ER >= 0.35)
      - Optimal entry via FVG 50% -> Order Block (OB) -> EMA10-EMA20 confluence
      - Anti-Sweep SL* = max(1.10 * sigma_1h, 1.15 * ATR15) or outside Sweep Wick ± 0.25 ATR
    """
    smc = qm["smc"]
    atr15 = max(float(smc.get("atr15", 5.0)), 2.5)
    sig_1h = max(float(qm.get("sig_1h", sigma_m15 * 2.0)), 4.0)
    verdict = qm.get("verdict", "WAIT")
    regime = qm.get("regime", "COMPRESSION")

    if verdict == "BLOCKED":
        header = f"⛔ <b>BLOCKED ({qm.get('block_reason', 'SHOCK')}) — XAUUSD v6.0</b>"
        body = (
            f"🛡️ <b>ĐỨNG NGOÀI AN TOÀN:</b> Phát hiện {qm.get('block_reason')} (<code>σ1h={sig_1h:.1f}$</code>).\n"
            f"📌 <b>Pool Thanh Khoản 24h:</b> <code>{smc['pool_lo']:,.2f}</code> – <code>{smc['pool_hi']:,.2f}</code>"
        )
        return header, body, True, [], None

    if verdict not in ("LONG_CONFIRMED", "SHORT_CONFIRMED"):
        header = f"⚪ <b>{regime} — CHỜ KÍCH HOẠT v6.0</b>"
        body = (
            f"⏳ <b>Chưa vào lệnh (Chờ đồng pha M15+H1 hoặc Sweep+MSB):</b>\n"
            f"• <b>Kịch bản BUY khi:</b> M15 đóng &gt; <code>{m15['ema10']:,.2f}</code> &amp; H1 lấy lại EMA10 (<code>{h1['ema10']:,.2f}</code>), hoặc quét đáy <code>{smc['pool_lo']:,.2f}</code> → MSB tăng.\n"
            f"• <b>Kịch bản SELL khi:</b> M15 đóng &lt; <code>{m15['ema10']:,.2f}</code> &amp; H1 dưới EMA10 (<code>{h1['ema10']:,.2f}</code>), hoặc quét đỉnh <code>{smc['pool_hi']:,.2f}</code> → MSB giảm.\n"
            f"• <b>Hộp Tích lũy (A):</b> <code>{smc['acc_lo']:,.2f}</code> – <code>{smc['acc_hi']:,.2f}</code> (EQ <code>{smc['acc_eq']:,.2f}</code>)"
        )
        return header, body, True, [], None

    d = 1 if verdict == "LONG_CONFIRMED" else -1
    side = "BUY" if d == 1 else "SELL"
    icon = "🟢" if d == 1 else "🔴"
    header = f"{icon} <b>{side} ({regime}) — XAUUSD v6.0</b>"

    ema_mid = round(0.5 * (m15["ema10"] + m15["ema20"]), 2)
    zone_tag = "EMA10-EMA20"
    if d == 1:
        fvg, ob = smc.get("fvg_bull"), smc.get("ob_bull")
        if fvg and m15["ema20"] <= fvg["mid"] <= p0:
            entry, zone_tag = fvg["mid"], "FVG 50%"
        elif ob and m15["ema20"] <= ob["mid"] <= p0:
            entry, zone_tag = ob["mid"], "Order Block"
        else:
            entry = min(ema_mid, round(p0 - 0.15 * atr15, 2))
        sl_star = round(entry - max(1.10 * sig_1h, 1.15 * atr15), 2)
        if smc.get("sweep_msb") and smc["sweep_msb"]["dir"] == 1:
            sl_star = round(min(smc["sweep_msb"]["wick"] - 0.25 * atr15, sl_star), 2)
        risk = max(entry - sl_star, 1.0)
        tp1 = round(entry + 1.25 * risk, 2)
        tp2 = round(entry + 2.35 * risk, 2)
        inv_text = f"⛔ <b>Khóa Sell ngược pha!</b> Hủy Buy nếu M15 đóng &lt; <code>{sl_star:,.2f}</code>"
    else:
        fvg, ob = smc.get("fvg_bear"), smc.get("ob_bear")
        if fvg and p0 <= fvg["mid"] <= m15["ema20"]:
            entry, zone_tag = fvg["mid"], "FVG 50%"
        elif ob and p0 <= ob["mid"] <= m15["ema20"]:
            entry, zone_tag = ob["mid"], "Order Block"
        else:
            entry = max(ema_mid, round(p0 + 0.15 * atr15, 2))
        sl_star = round(entry + max(1.10 * sig_1h, 1.15 * atr15), 2)
        if smc.get("sweep_msb") and smc["sweep_msb"]["dir"] == -1:
            sl_star = round(max(smc["sweep_msb"]["wick"] + 0.25 * atr15, sl_star), 2)
        risk = max(sl_star - entry, 1.0)
        tp1 = round(entry - 1.25 * risk, 2)
        tp2 = round(entry - 2.35 * risk, 2)
        inv_text = f"⛔ <b>Khóa Buy ngược pha!</b> Hủy Sell nếu M15 đóng &gt; <code>{sl_star:,.2f}</code>"

    wkb_rej = calc_wkb_reject(risk, sig_1h)
    rr_net = (abs(tp2 - entry) - 0.60) / (risk + 0.60)
    mc_stats = evaluate_barrier(paths, side, entry, sl_star, tp2, fill_window=120, cost=0.60)

    if wkb_rej < 0.72 or rr_net < 1.35:
        body = (
            f"⚠️ <b>CHỜ SETUP TỐT HƠN:</b> WKB Rejection=<code>{wkb_rej*100:.1f}%</code>, R:R=<code>{rr_net:.2f}</code> chưa đạt ngưỡng tối thiểu.\n"
            f"• Mốc tham khảo {side}: Entry <code>{entry:,.2f}</code> | SL* <code>{sl_star:,.2f}</code>"
        )
        return header, body, True, [], None

    # Confirmation Breakout/Immediate trigger so trader never misses runaway wave
    conf_entry = round(p0 + d * 0.15 * atr15, 2)
    setup_obj = {
        "label": f"{side} {regime[:10]} ({zone_tag})",
        "side": side,
        "entry": round(entry, 2),
        "sl": sl_star,
        "orig_sl": sl_star,
        "tp1": tp1,
        "tp2": tp2,
        "risk": round(risk, 2),
        "rr_net": round(rr_net, 2),
        "wkb_rej": round(wkb_rej * 100.0, 1),
        "zone_tag": zone_tag,
        "invalidation": sl_star,
        "state": "PENDING",
        "tp1_hit": False,
        "tp2_hit": False,
        "locked_r": 0.0,
        "rem_weight": 1.0,
        "checks": 0,
    }

    body = (
        f"🎯 <b>SETUP TỐI ƯU ZEUS v6.0 (0.01 lot • Phí 0.6$)</b>\n"
        f"• <b>Vùng vào tối ưu ({zone_tag}):</b> <code>{entry:,.2f}</code> <i>(hoặc Breakout nếu đóng qua <code>{conf_entry:,.2f}</code>)</i>\n"
        f"• 🔒 <b>SL* Anti-Sweep:</b> <code>{sl_star:,.2f}</code> (Risk: <code>{risk:.1f}$</code> | WKB Reject: <code>{wkb_rej*100:.1f}%</code>)\n"
        f"• 🏁 <b>TP1 (Chốt 40% → BE+0.1R):</b> <code>{tp1:,.2f}</code>\n"
        f"• 🚀 <b>TP2 (Cổng Swing Hold):</b> <code>{tp2:,.2f}</code> (R:R ròng <code>1:{rr_net:.2f}</code>)\n"
        f"• 📊 <i>MC 2h Fill: {mc_stats['fill']:.0f}% | EV_eff: {mc_stats['eff_ev_r']:+.2f}R</i>\n\n"
        f"{inv_text}"
    )
    return header, body, False, [setup_obj], setup_obj


def send_telegram(message: str, silent: bool = False):
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": message,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
        "disable_notification": silent,
    }
    r = requests.post(url, json=payload, timeout=20)
    r.raise_for_status()


def send_telegram_photo(image_path: str, caption: str, silent: bool = False):
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    with open(image_path, "rb") as img:
        r = requests.post(
            url,
            data={"chat_id": chat_id, "caption": caption, "parse_mode": "HTML", "disable_notification": str(silent).lower()},
            files={"photo": img},
            timeout=30,
        )
    r.raise_for_status()


def detect_amd_session(now_dt: datetime) -> tuple[str | None, str]:
    hr = now_dt.hour
    if 7 <= hr <= 8:
        return "DAY_OPEN_ASIA", "ĐẦU NGÀY • PHIÊN Á"
    if 14 <= hr <= 15:
        return "LONDON_OPEN", "VÀO PHIÊN ÂU (LONDON)"
    if 19 <= hr <= 21:
        return "NY_OPEN", "VÀO PHIÊN MỸ (NEW YORK)"
    return None, "PHIÊN HIỆN TẠI"


def should_send_amd_photo(now_dt: datetime, force_send: bool, state_path: str = "data/amd_state.json") -> tuple[bool, str, str]:
    tag, title = detect_amd_session(now_dt)
    if force_send:
        return True, tag or f"MANUAL_{now_dt.strftime('%H%M')}", title
    if tag is None:
        return False, "", title
    key = f"{now_dt.strftime('%Y-%m-%d')}:{tag}"
    last_key = ""
    if os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                last_key = json.load(f).get("last_key", "")
        except Exception:
            last_key = ""
    return (last_key != key), key, title


def mark_amd_sent(key: str, state_path: str = "data/amd_state.json") -> None:
    os.makedirs(os.path.dirname(state_path) or ".", exist_ok=True)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump({"last_key": key}, f)


def append_daily_backlog(now_dt: datetime, p0: float, htf_gate: str, qm: dict, daily_dir: str = "data/daily") -> str:
    os.makedirs(daily_dir, exist_ok=True)
    day_str = now_dt.strftime("%Y-%m-%d")
    out_path = os.path.join(daily_dir, f"{day_str}_alert_backlog.csv")
    row = {
        "dt_vn": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "price": round(p0, 2),
        "htf_gate": htf_gate,
        "regime": qm["regime"],
        "verdict": qm["verdict"],
        "block_reason": qm["block_reason"],
        "amd_phase": qm["smc"]["amd_phase"],
        "vol_ratio": qm["vol_ratio"],
        "vr2": qm["vr2"],
        "hurst": qm["hurst"],
        "wavelet_er": qm["wavelet_er"],
        "adx_h1": qm["adx_h1"],
        "qkernel_z": qm["qkernel_z"],
    }
    file_exists = os.path.exists(out_path)
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    return out_path


def format_message(
    now_vn: str,
    source_label: str,
    p0: float,
    sigma_m15: float,
    vol_ratio: float,
    w_trend: float,
    m15: dict,
    h1: dict,
    h4: dict,
    q: dict,
    paths: np.ndarray,
    htf_gate: str,
    qm: dict,
    tracker_updates: list[str],
    active_setups: list[dict],
) -> tuple[str, bool, list[dict], dict | None]:
    header, plan_body, is_wait, qc_specs, setup_obj = build_scenarios(paths, p0, sigma_m15, m15, h1, h4, q, qm)
    smc = qm["smc"]

    p1 = paths[:, 60]
    p2 = paths[:, 120]
    p4 = paths[:, 240]
    mc_mode = "Scattering Student-t ν=4.5" if qm["verdict"] in ("LONG_CONFIRMED", "SHORT_CONFIRMED") else f"Compression OU (θ=0.08)"

    tracker_block = ""
    if tracker_updates or active_setups:
        t_lines = ["📋 <b>QUẢN LÝ LỆNH 4 TRẠNG THÁI (0.01 lot)</b>"]
        for u in tracker_updates:
            t_lines.append(f"• {u}")
        for s in active_setups:
            t_lines.append(
                f"• [{s['state']}] <b>{s['label']}</b> | In <code>{s['entry']:,.2f}</code> | SL <code>{s['sl']:,.2f}</code> | TP1/2 <code>{s['tp1']:,.2f}/{s['tp2']:,.2f}</code>"
            )
        tracker_block = "\n".join(t_lines) + "\n\n"

    msg = (
        f"{header}\n"
        f"🕒 {now_vn} GMT+7 • {source_label}\n"
        f"💰 <b>Giá đóng M15:</b> <code>{p0:,.2f}</code> | σM15: <code>{sigma_m15:.2f}$</code> ({vol_ratio:.2f}x) | Biên 24h: <code>{qm['day_range']:.1f}$</code>\n\n"
        f"{tracker_block}"
        f"🔬 <b>ZEUS v6.0 QUANTUM-SMC + AMD</b>\n"
        f"• <b>Pha AMD:</b> <code>{smc['amd_phase']}</code> ({smc['manip_dir']})\n"
        f"• <b>Hộp A:</b> <code>{smc['acc_lo']:,.2f}</code>–<code>{smc['acc_hi']:,.2f}</code> | <b>Pool 24h:</b> <code>{smc['pool_lo']:,.2f}</code>–<code>{smc['pool_hi']:,.2f}</code>\n"
        f"• VR(2) <code>{qm['vr2']:.2f}</code> • Hurst <code>{qm['hurst']:.2f}</code> • Wavelet ER <code>{qm['wavelet_er']:.2f}</code> • GARCH/EWMA <code>{qm['vol_ratio']:.2f}x</code>\n\n"
        f"{plan_body}\n\n"
        f"<b>ĐA KHUNG (Nến Đóng)</b>\n"
        f"{m15['icon']} M15 <b>{m15['bias']}</b> | {h1['icon']} H1 <b>{h1['bias']}</b> (ADX {qm['adx_h1']:.1f}) | {h4['icon']} H4 <b>{h4['bias']}</b>\n"
        f"RSI <code>{m15['rsi']:.1f}</code> • Z20 <code>{m15['z20']:+.2f}</code> • EMA10/20/50: <code>{m15['ema10']:.1f}/{m15['ema20']:.1f}/{m15['ema50']:.1f}</code>\n\n"
        f"<b>DỰ BÁO PHÂN PHỐI D ({mc_mode})</b>\n"
        f"1h: <code>{np.mean(p1):,.2f}</code> [{np.percentile(p1,16):,.1f}–{np.percentile(p1,84):,.1f}]\n"
        f"2h: <code>{np.mean(p2):,.2f}</code> [{np.percentile(p2,16):,.1f}–{np.percentile(p2,84):,.1f}]\n"
        f"4h: <code>{np.mean(p4):,.2f}</code> [{np.percentile(p4,16):,.1f}–{np.percentile(p4,84):,.1f}]"
    )
    return msg, is_wait, qc_specs, setup_obj


def load_local_test_candles(csv_path: str):
    """Load local OHLCV CSV (e.g., H1/M15) for offline dry-run verification."""
    df = pd.read_csv(csv_path).tail(300).reset_index(drop=True)
    return df, df, df, f"Local CSV ({os.path.basename(csv_path)})"


def wait_until_exact_hour(target_second: int = 2) -> None:
    now = datetime.now(timezone.utc)
    if now.minute >= 50:
        next_hour = (now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1, seconds=target_second))
        wait_sec = (next_hour - now).total_seconds()
        if 0 < wait_sec <= 620:
            print(f"[Exact-Hour] Waiting {wait_sec:.1f}s until {next_hour.strftime('%H:%M:%S')} UTC...")
            time.sleep(wait_sec)


def main():
    parser = argparse.ArgumentParser(description="ZEUS Quant v6.0 Quantum-SMC + AMD XAUUSD Alert")
    parser.add_argument("--dry-run", action="store_true", help="Print alert & render AMD snapshot without sending to Telegram")
    parser.add_argument("--csv-test", help="Optional local CSV path for offline verification")
    parser.add_argument("--wait-exact-hour", action="store_true", help="Wait until :00:02 of next hour before fetching & alerting")
    parser.add_argument("--send-amd", action="store_true", help="Force generating and sending AMD Snapshot image")
    args = parser.parse_args()

    if args.wait_exact_hour and not args.dry_run:
        wait_until_exact_hour(target_second=2)

    now_dt = datetime.now(VN_TZ)
    now_vn = now_dt.strftime("%H:%M %d/%m")
    if args.csv_test:
        m15_raw, h1_raw, h4_raw, source_label = load_local_test_candles(args.csv_test)
    else:
        m15_raw, h1_raw, h4_raw, source_label = get_candles()

    # Strictly anti-repaint: strip the currently forming candle from signal calculation
    m15_closed = m15_raw.iloc[:-1].reset_index(drop=True) if len(m15_raw) > 50 else m15_raw
    h1_closed = h1_raw.iloc[:-1].reset_index(drop=True) if len(h1_raw) > 50 else h1_raw
    h4_closed = h4_raw.iloc[:-1].reset_index(drop=True) if len(h4_raw) > 50 else h4_raw
    m15_live = m15_raw.iloc[-1] if len(m15_raw) > 1 else None

    m15 = analyze_tf(m15_closed)
    h1 = analyze_tf(h1_closed)
    h4 = analyze_tf(h4_closed)
    pivots = calc_fib_pivots(h1_closed)
    p0 = m15["price"]

    sigma_short = parkinson_vol(m15_closed, 16)
    sigma_base = parkinson_vol(m15_closed, 96)
    vol_ratio = sigma_short / sigma_base if sigma_base > 0 else 1.0
    sigma_m15 = 0.50 * min(sigma_short, sigma_base * 1.45) + 0.50 * sigma_base
    sigma_1h = sigma_m15 * 2.0

    htf_gate = get_htf_gate(h1, h4)
    q = solve_quantum_well(p0, sigma_1h, m15, h1, h4, pivots)
    qm = evaluate_quantum_state(h1_closed, m15_closed)

    existing_setups = load_active_setups()
    active_setups, tracker_updates = update_active_setups(existing_setups, m15_closed, m15_live, now_vn)

    drift_h1 = float(np.clip(h1["ema_spread"] * 0.14, -1.2, 1.2))
    drift_m15 = float(np.clip(m15["ema_spread"] * 0.28, -1.2, 1.2))
    mu_m15 = 0.65 * drift_h1 + 0.35 * drift_m15
    w_trend = float(np.clip(0.35 + (qm["adx_h1"] / 50.0) * 0.52, 0.40, 0.70))

    paths = simulate_paths(
        p0, q["x0"], sigma_m15, mu_m15, w_trend, regime=qm["regime"], verdict=qm["verdict"]
    )
    msg, is_wait, qc_specs, setup_obj = format_message(
        now_vn, source_label, p0, sigma_m15, vol_ratio, w_trend, m15, h1, h4, q, paths, htf_gate, qm, tracker_updates, active_setups
    )

    updated_setups = register_new_setups(active_setups, qc_specs, max_active=1)
    save_active_setups(updated_setups)
    backlog_path = append_daily_backlog(now_dt, p0, htf_gate, qm)

    # Render & Send AMD Snapshot Image at Start of Day & Session Opens (or --send-amd)
    send_amd, amd_key, amd_title = should_send_amd_photo(now_dt, args.send_amd)
    amd_img_path = None
    if send_amd:
        amd_img_path = render_amd_snapshot(
            m15_closed, qm, paths, setup_obj, amd_title, now_vn, source_label, out_path="data/amd_snapshot.png"
        )
        smc = qm["smc"]
        p4_mean = float(np.mean(paths[:, 240]))
        amd_caption = (
            f"📸 <b>AMD SNAPSHOT • {amd_title}</b> ({now_vn} GMT+7)\n"
            f"• Pha: <code>{smc['amd_phase']}</code>\n"
            f"• A (Hộp): <code>{smc['acc_lo']:,.2f}</code>–<code>{smc['acc_hi']:,.2f}</code> | M: <code>{smc['manip_dir']}</code>\n"
            f"• D (Dự báo 4h): <code>{p4_mean:,.2f}</code> [{np.percentile(paths[:,240],16):,.1f}–{np.percentile(paths[:,240],84):,.1f}]"
        )

    radar = evaluate_squeeze_radar(m15_closed)
    radar_msg = format_squeeze_alert(radar) if radar["level"] != "NONE" else None

    if args.dry_run:
        if radar_msg:
            print(radar_msg + "\n")
        print(msg)
        if amd_img_path:
            print(f"\n[DRY-RUN AMD PHOTO] Rendered to {amd_img_path} | title={amd_title}")
        print(f"\n[DRY-RUN] Backlog={backlog_path} | regime={qm['regime']} | verdict={qm['verdict']} | qc_new={len(qc_specs)} | active={len(updated_setups)}")
    else:
        if amd_img_path:
            send_telegram_photo(amd_img_path, amd_caption, silent=False)
            mark_amd_sent(amd_key)
        if radar_msg and should_alert(radar):
            send_telegram(radar_msg, silent=(radar["level"] != "HIGH"))
        send_telegram(msg, silent=is_wait)
        print(f"Sent ZEUS Quant v6.0 alert! (regime={qm['regime']}, verdict={qm['verdict']}, amd_photo={bool(amd_img_path)}, squeeze={radar['level']}, active={len(updated_setups)})")


if __name__ == "__main__":
    main()
