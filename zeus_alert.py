import argparse
import csv
import os
import math
import time
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import requests

from quantum_models import evaluate_quantum_state
from setup_tracker import load_active_setups, save_active_setups, update_active_setups, register_new_setups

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
    """Fallback using yfinance (GC=F gold futures proxy; no API key required)."""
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
    p0: float, eq: float, sigma_m15: float, mu_m15: float, w_trend: float, regime: str = "BOUND_SIDEWAY"
) -> np.ndarray:
    """
    ZEUS Quant v4.0 — Dual-Hamiltonian Jump-Diffusion Monte Carlo (25,000 paths, Student-t nu=4.5):
      - BOUND_SIDEWAY (R_K < 1.0): Mixed Trend + OU Harmonic Well mean-reversion to eq.
      - SCATTERING_BULL / SCATTERING_BEAR (R_K >= 1.0): Free propagating wavepacket (no fake OU rubber-band).
    """
    rng = np.random.default_rng(42)
    n_paths = 30000
    t_mins = 240
    dt_bar = 1.0 / 15.0
    theta_ou = 0.18

    # Student-t (df=4.5) normalized to unit variance: std(t_df) = sqrt(df / (df - 2))
    df_t = 4.5
    t_scale = math.sqrt((df_t - 2.0) / df_t)
    z = rng.standard_t(df_t, size=(n_paths, t_mins)) * t_scale

    # Rare Poisson jump component (~1.2% chance per hour -> 0.0002 per minute)
    jump_mask = rng.random((n_paths, t_mins)) < 0.0002
    jump_sizes = rng.normal(0.0, sigma_m15 * 0.9, size=(n_paths, t_mins)) * jump_mask

    paths = np.zeros((n_paths, t_mins + 1))
    paths[:, 0] = p0

    if regime in ("SCATTERING_BULL", "SCATTERING_BEAR"):
        # Free wavepacket: 100% scattering trend, zero artificial OU pull-back
        n_trend = n_paths
        # Ensure drift sign matches scattering direction
        vg = abs(mu_m15) if regime == "SCATTERING_BULL" else -abs(mu_m15)
        if abs(vg) < 0.15:
            vg = 0.25 if regime == "SCATTERING_BULL" else -0.25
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


def build_scenarios(
    paths: np.ndarray, p0: float, sigma_m15: float, m15: dict, h1: dict, h4: dict, q: dict, htf_gate: str, qm: dict, pivots: dict, h1_df: pd.DataFrame
) -> tuple[str, str, bool, list[dict]]:
    """
    ZEUS Quant v5.0 — Anti-Sweep Structural SL* (H1 ATR-scaled) + Donchian 20h Breakout & Sweep-Retest
    Fixes tight EMA20+1.5$ stop-hunts by placing SL* outside H1 ATR sweep zone (>= 1.15 * H1 ATR)
    and adding exact Breakout Stop entries alongside deep Sweep-Pullback entries.
    """
    effective_gate = htf_gate
    if qm.get("regime") == "SCATTERING_BULL":
        effective_gate = "LONG_ONLY"
    elif qm.get("regime") == "SCATTERING_BEAR":
        effective_gate = "SHORT_ONLY"

    # Liquidity Sweep Reversal Override: never chase SHORT right after an SSL bottom sweep (or LONG after BSL top sweep)
    sweep_sig = qm.get("sweep_signal", "NONE")
    if sweep_sig == "SWEEP_LOW_BULLISH":
        effective_gate = "LONG_ONLY"
        qm["regime"] = f"SSL_SWEEP_LONG ({qm.get('sweep_level', 0):,.2f})"
    elif sweep_sig == "SWEEP_HIGH_BEARISH":
        effective_gate = "SHORT_ONLY"
        qm["regime"] = f"BSL_SWEEP_SHORT ({qm.get('sweep_level', 0):,.2f})"

    atr_h1 = max(float(qm.get("atr14", 15.0)), 10.0)
    anti_sweep_sl_dist = round(max(1.15 * atr_h1, 2.2 * sigma_m15, 16.0), 2)
    bo_hi_20 = round(float(h1_df["high"].iloc[-21:-1].max()), 2) if len(h1_df) >= 22 else round(p0 + atr_h1, 2)
    bo_lo_20 = round(float(h1_df["low"].iloc[-21:-1].min()), 2) if len(h1_df) >= 22 else round(p0 - atr_h1, 2)
    swing_hi_12 = round(float(h1_df["high"].iloc[-12:].max()), 2) if len(h1_df) >= 12 else round(p0 + atr_h1, 2)
    swing_lo_12 = round(float(h1_df["low"].iloc[-12:].min()), 2) if len(h1_df) >= 12 else round(p0 - atr_h1, 2)

    if effective_gate == "LONG_ONLY":
        side = "BUY"
        header = f"🟢 <b>LONG ONLY ({qm.get('regime', 'HTF')}) — XAUUSD v5.0</b>"
        is_wait = False
        # Anti-Sweep SL* outside 12h Swing Low + 0.35*H1_ATR (never tight EMA20+1.5$)
        sl_star = round(min(swing_lo_12 - 0.35 * atr_h1, p0 - anti_sweep_sl_dist), 2)
        tp_star = round(max(pivots["R1"], p0 + 2.2 * atr_h1), 2)
        bo_entry = round(max(bo_hi_20 + 0.15 * atr_h1, p0 + 1.0), 2)
        candidates = [
            ("Breakout STOP (20h Hi)", bo_entry),
            ("Sweep-Retest (H1 EMA20)", round(min(h1["ema20"], p0 - 0.25 * atr_h1), 2)),
            ("Deep Liquidity (H1 EMA50)", round(min(h1["ema50"], p0 - 0.55 * atr_h1), 2)),
        ]
        inv_text = f"⛔ <b>Khóa Sell ngược pha!</b> Hủy Buy nếu H1 đóng &lt; <code>{sl_star:,.2f}</code> (Breakout 20h: <code>{bo_hi_20:,.2f}</code>)"

    elif effective_gate == "SHORT_ONLY":
        side = "SELL"
        header = f"🔴 <b>SHORT ONLY ({qm.get('regime', 'HTF')}) — XAUUSD v5.0</b>"
        is_wait = False
        # Anti-Sweep SL* outside 12h Swing High + 0.35*H1_ATR (never tight EMA20+1.5$)
        sl_star = round(max(swing_hi_12 + 0.35 * atr_h1, p0 + anti_sweep_sl_dist), 2)
        tp_star = round(min(pivots["S1"], p0 - 2.2 * atr_h1), 2)
        bo_entry = round(min(bo_lo_20 - 0.15 * atr_h1, p0 - 1.0), 2)
        candidates = [
            ("Breakout STOP (20h Lo)", bo_entry),
            ("Sweep-Retest (H1 EMA20)", round(max(h1["ema20"], p0 + 0.25 * atr_h1), 2)),
            ("Deep Liquidity (H1 EMA50)", round(max(h1["ema50"], p0 + 0.55 * atr_h1), 2)),
        ]
        inv_text = f"⛔ <b>Khóa Buy ngược pha!</b> Hủy Sell nếu H1 đóng &gt; <code>{sl_star:,.2f}</code> (Breakout 20h: <code>{bo_lo_20:,.2f}</code>)"

    else:
        header = "⚪ <b>BOUND SIDEWAY / CHỜ BREAKOUT — XAUUSD v5.0</b>"
        is_wait = True
        body = (
            f"<b>CHỜ BREAKOUT 20H (H1 ATR = {atr_h1:.1f}$ • Không đón đầu trong hộp)</b>\n"
            f"🟢 <b>BUY STOP Breakout:</b> <code>{bo_hi_20 + 0.15 * atr_h1:,.2f}</code> | SL* <code>{bo_hi_20 - anti_sweep_sl_dist:,.2f}</code> | TP* <code>{bo_hi_20 + 2.2 * atr_h1:,.2f}</code>\n"
            f"🔴 <b>SELL STOP Breakout:</b> <code>{bo_lo_20 - 0.15 * atr_h1:,.2f}</code> | SL* <code>{bo_lo_20 + anti_sweep_sl_dist:,.2f}</code> | TP* <code>{bo_lo_20 - 2.2 * atr_h1:,.2f}</code>\n\n"
            f"📌 <b>Biên hộp 20h:</b> <code>{bo_lo_20:,.2f}</code> – <code>{bo_hi_20:,.2f}</code>"
        )
        return header, body, is_wait, []

    # Execution Router: lock out Near/Market chase when |Z20| >= 1.5 or Momentum Decelerating (v*a < 0)
    pullback_only = abs(m15["z20"]) >= 1.5 or m15["decel"]
    router_note = ""
    if pullback_only:
        candidates = [c for c in candidates if not c[0].startswith("Near")]
        reasons = []
        if abs(m15["z20"]) >= 1.5:
            reasons.append(f"|Z20|={abs(m15['z20']):.2f}≥1.5")
        if m15["decel"]:
            reasons.append("Đà giảm tốc (v·a&lt;0)")
        router_note = f"⚠️ <b>Khóa đuổi giá ({', '.join(reasons)}) → Chỉ chờ Pullback Limit</b>"

    # Deduplicate and evaluate all candidates on the SINGLE fixed (sl_star, tp_star)
    evaluated = []
    seen = set()
    for label, entry in candidates:
        if entry in seen:
            continue
        seen.add(entry)
        risk = abs(entry - sl_star)
        reward = abs(tp_star - entry)
        if risk < 2.5 or reward < 2.5:
            continue
        rr_net = (reward - 0.60) / (risk + 0.60)
        stats = evaluate_barrier(paths, side, entry, sl_star, tp_star, cost=0.60)
        passed = (rr_net >= 1.30) and (stats["eff_ev_r"] >= 0.10) and (stats["ev_lcb"] > 0.0)
        evaluated.append((label, entry, risk, rr_net, stats, passed))

    if not evaluated:
        return header, "⚠️ Không tìm thấy điểm vào hợp lệ trên mốc SL* cố định.", True, []

    valid_indices = [i for i, item in enumerate(evaluated) if item[5]]
    best_idx = max(valid_indices, key=lambda i: evaluated[i][4]["eff_ev_r"]) if valid_indices else max(
        range(len(evaluated)), key=lambda i: evaluated[i][4]["eff_ev_r"]
    )
    best_label, best_entry, best_risk, best_rr, best_stats, best_passed = evaluated[best_idx]

    lines = [
        f"<b>TỐI ƯU 1 LỆNH DUY NHẤT (ZEUS v4.2 • 0.01 lot • Phí 0.6$)</b>",
        f"🔒 <b>SL* cố định (Lượng tử):</b> <code>{sl_star:,.2f}</code> | 🎯 <b>TP* cố định:</b> <code>{tp_star:,.2f}</code>",
    ]
    if router_note:
        lines.append(router_note)
    lines.append("")

    for idx, (label, entry, risk, rr_net, st, passed) in enumerate(evaluated):
        mark = "⭐" if (idx == best_idx and passed) else ("✅" if passed else "⛔")
        lines.append(
            f"{mark} <b>{label}</b> <code>{entry:,.2f}</code> • Risk <code>{risk:.1f}$</code> | R:R <code>{rr_net:.2f}</code> | "
            f"Fill <code>{st['fill']:.0f}%</code> | EV_eff <code>{st['eff_ev_r']:+.2f}R</code> | LCB <code>{st['ev_lcb']:+.2f}$</code>"
        )

    qc_specs = []
    if best_passed and qm.get("verdict") != "BLOCKED":
        tp1_be = round(best_entry + 0.55 * (tp_star - best_entry), 2)
        lines.append(
            f"\n🏆 <b>CHỌN 1 LỆNH TỐI ƯU (E*):</b> {side} <code>{best_entry:,.2f}</code> | "
            f"SL* <code>{sl_star:,.2f}</code> (-{best_risk:.1f}$) | TP1 (50%→BE) <code>{tp1_be:,.2f}</code> | TP* <code>{tp_star:,.2f}</code>"
        )
        qc_specs.append({
            "label": f"{side} E* ({best_label})",
            "side": side,
            "entry": best_entry,
            "sl": sl_star,
            "tp1": tp1_be,
            "tp2": tp_star,
            "invalidation": sl_star,
            "state": "PENDING",
            "ev_usd": round(best_stats["ev_usd"], 2),
        })
    else:
        is_wait = True
        lines.append("\n⛔ <b>WAIT / KHÔNG VÀO LỆNH:</b> Chưa đạt đủ 3 cửa (<code>R:R≥1.30</code>, <code>EV_eff≥+0.10R</code>, <code>EV_LCB&gt;0</code>).")

    lines.append(f"\n{inv_text}")
    return header, "\n".join(lines), is_wait, qc_specs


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


def append_daily_backlog(now_dt: datetime, p0: float, htf_gate: str, qm: dict, daily_dir: str = "data/daily") -> str:
    """Append hourly alert snapshot to data/daily/YYYY-MM-DD_alert_backlog.csv for self-review."""
    os.makedirs(daily_dir, exist_ok=True)
    day_str = now_dt.strftime("%Y-%m-%d")
    out_path = os.path.join(daily_dir, f"{day_str}_alert_backlog.csv")
    row = {
        "dt_vn": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "price": round(p0, 2),
        "htf_gate": htf_gate,
        "verdict": qm["verdict"],
        "block_reason": qm["block_reason"],
        "vol_ratio": qm["vol_ratio"],
        "wavelet_slope": qm["wavelet_slope"],
        "wavelet_er": qm["wavelet_er"],
        "heston_mr": qm["heston_mr"],
        "heston_rho": qm["heston_rho"],
        "qkernel_fv": qm["qkernel_fv"],
        "qkernel_z": qm["qkernel_z"],
        "footprint_delta": qm["footprint_delta"],
        "absorption": qm["absorption"],
        "wall_above_atr": qm["wall_above_atr"],
        "wall_below_atr": qm["wall_below_atr"],
    }
    file_exists = os.path.exists(out_path)
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    return out_path


def format_message(now_vn: str, source_label: str, p0: float, sigma_m15: float, vol_ratio: float,
                   w_trend: float, m15: dict, h1: dict, h4: dict, q: dict, paths: np.ndarray,
                   htf_gate: str, qm: dict, pivots: dict, h1_df: pd.DataFrame, tracker_updates: list[str], active_setups: list[dict]) -> tuple[str, bool, list[dict]]:
    header, plan_body, is_wait, qc_specs = build_scenarios(paths, p0, sigma_m15, m15, h1, h4, q, htf_gate, qm, pivots, h1_df)

    if qm["verdict"] == "BLOCKED":
        is_wait = True
        qm_badge = f"⛔ <b>BLOCKED</b> (<code>{qm['block_reason']}</code>)"
    elif qm["verdict"] == "LONG_CONFIRMED":
        qm_badge = "🟢 <b>LONG CONFIRMED</b>"
    elif qm["verdict"] == "SHORT_CONFIRMED":
        qm_badge = "🔴 <b>SHORT CONFIRMED</b>"
    else:
        qm_badge = "⚪ <b>NEUTRAL</b> (Chưa đủ ngưỡng q-Kernel/Wavelet)"

    p1 = paths[:, 60]
    p2 = paths[:, 120]
    p4 = paths[:, 240]
    mc_mode = "Scattering Student-t ν=4.5" if qm.get("regime") != "BOUND_SIDEWAY" else f"Bound Trend {w_trend*100:.0f}% / OU {(1-w_trend)*100:.0f}%"

    tracker_block = ""
    if tracker_updates or active_setups:
        t_lines = ["📋 <b>QUẢN LÝ LỆNH THEO DÕI (0.01 lot)</b>"]
        for u in tracker_updates:
            t_lines.append(f"• {u}")
        for s in active_setups:
            t_lines.append(
                f"• [{s['state']}] {s['side']} <code>{s['entry']:,.2f}</code> | SL <code>{s['sl']:,.2f}</code> | TP1/2 <code>{s['tp1']:,.2f}/{s['tp2']:,.2f}</code>"
            )
        tracker_block = "\n".join(t_lines) + "\n\n"

    msg = (
        f"{header}\n"
        f"🕒 {now_vn} GMT+7 • {source_label}\n"
        f"💰 <b>Giá:</b> <code>{p0:,.2f}</code> | σM15: <code>{sigma_m15:.2f}$</code> ({vol_ratio:.2f}x) | Biên ngày: <code>{qm.get('day_range', 0):.1f}$</code>\n\n"
        f"{tracker_block}"
        f"🔬 <b>ZEUS v4.0 UNIFIED</b> • {qm_badge}\n"
        f"• Dual-Hamiltonian: <b>{qm.get('regime', 'BOUND_SIDEWAY')}</b> (R_K=<code>{qm.get('r_kinetic', 0):.2f}</code>)\n"
        f"• q-Kernel (q=1.65): FV <code>{qm['qkernel_fv']:,.2f}</code> | Z <code>{qm['qkernel_z']:+.2f}</code>\n"
        f"• Wavelet Haar: Slope <code>{qm['wavelet_slope']:+.4f}</code> | ER <code>{qm['wavelet_er']:.2f}</code>\n"
        f"• GARCH/EWMA: <code>{qm['vol_ratio']:.2f}x</code> | Heston MR <code>{qm['heston_mr']:+.2f}</code> (ρ <code>{qm['heston_rho']:+.2f}</code>)\n"
        f"• Footprint Δ: <code>{qm['footprint_delta']:+.2f}</code> | Wall ↑/↓: <code>{qm['wall_above_atr']:.2f}</code>/<code>{qm['wall_below_atr']:.2f}</code> ATR\n\n"
        f"⚛️ <b>LƯỢNG TỬ (Schrödinger + WKB)</b>\n"
        f"• Kỳ vọng ⟨x⟩: <code>{q['e_x']:,.2f}</code> ± <code>{q['delta_x']:.1f}$</code> (n0: {q['w0']:.0f}% | n1: {q['w1']:.0f}%)\n"
        f"• Đỉnh n=0: <code>{q['peak_n0']:,.2f}</code> | Nút n=1: <code>{q['node_dn_n1']:,.2f}</code> / <code>{q['node_up_n1']:,.2f}</code>\n"
        f"• Xuyên hầm trên: <code>{q['t_up']:.1f}%</code> | Phản xạ sàn: <code>{q['r_dn']:.1f}%</code>\n\n"
        f"{plan_body}\n\n"
        f"<b>ĐA KHUNG</b>\n"
        f"{m15['icon']} M15 <b>{m15['bias']}</b> | {h1['icon']} H1 <b>{h1['bias']}</b> (ADX {h1['adx']:.1f}) | {h4['icon']} H4 <b>{h4['bias']}</b>\n"
        f"RSI <code>{m15['rsi']:.1f}</code> • Z20 <code>{m15['z20']:+.2f}</code> • ER <code>{m15['er10']:.2f}</code>\n"
        f"EMA10/20/50/200: <code>{m15['ema10']:.1f}/{m15['ema20']:.1f}/{m15['ema50']:.1f}/{m15['ema200']:.1f}</code>\n\n"
        f"<b>MONTE CARLO v4.0</b> <i>({mc_mode})</i>\n"
        f"1h: <code>{np.mean(p1):,.2f}</code> [{np.percentile(p1,16):,.1f}–{np.percentile(p1,84):,.1f}]\n"
        f"2h: <code>{np.mean(p2):,.2f}</code> [{np.percentile(p2,16):,.1f}–{np.percentile(p2,84):,.1f}]\n"
        f"4h: <code>{np.mean(p4):,.2f}</code> [{np.percentile(p4,16):,.1f}–{np.percentile(p4,84):,.1f}]"
    )
    return msg, is_wait, qc_specs


def load_local_test_candles(csv_path: str):
    """Load local OHLCV CSV (e.g., H1) for offline dry-run verification."""
    df = pd.read_csv(csv_path).tail(300).reset_index(drop=True)
    return df, df, df, f"Local CSV ({os.path.basename(csv_path)})"


def wait_until_exact_hour(target_second: int = 2) -> None:
    """If started early (minute 50-59), sleep until exact top of the next hour (:00:02) so H1/M15 candle is closed."""
    now = datetime.now(timezone.utc)
    if now.minute >= 50:
        next_hour = (now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1, seconds=target_second))
        wait_sec = (next_hour - now).total_seconds()
        if 0 < wait_sec <= 620:
            print(f"[Exact-Hour] Waiting {wait_sec:.1f}s until {next_hour.strftime('%H:%M:%S')} UTC...")
            time.sleep(wait_sec)


def main():
    parser = argparse.ArgumentParser(description="ZEUS Quant v4.0 Unified XAUUSD Alert")
    parser.add_argument("--dry-run", action="store_true", help="Print alert message without sending to Telegram")
    parser.add_argument("--csv-test", help="Optional local CSV path for offline verification")
    parser.add_argument("--wait-exact-hour", action="store_true", help="Wait until :00:02 of next hour before fetching & alerting")
    args = parser.parse_args()

    if args.wait_exact_hour and not args.dry_run:
        wait_until_exact_hour(target_second=2)

    now_dt = datetime.now(VN_TZ)
    now_vn = now_dt.strftime("%H:%M %d/%m")
    if args.csv_test:
        m15_df, h1_df, h4_df, source_label = load_local_test_candles(args.csv_test)
    else:
        m15_df, h1_df, h4_df, source_label = get_candles()

    m15 = analyze_tf(m15_df)
    h1 = analyze_tf(h1_df)
    h4 = analyze_tf(h4_df)
    pivots = calc_fib_pivots(h1_df)
    p0 = m15["price"]

    sigma_short = parkinson_vol(m15_df, 16)
    sigma_base = parkinson_vol(m15_df, 96)
    vol_ratio = sigma_short / sigma_base if sigma_base > 0 else 1.0
    sigma_m15 = 0.50 * min(sigma_short, sigma_base * 1.45) + 0.50 * sigma_base
    sigma_1h = sigma_m15 * 2.0

    htf_gate = get_htf_gate(h1, h4)
    q = solve_quantum_well(p0, sigma_1h, m15, h1, h4, pivots)
    qm = evaluate_quantum_state(h1_df)

    # Calibrated Dual-Hamiltonian switch: on high-range trend days (>=35$) with M15=H1=H4 aligned
    # and R_K >= 0.85, disable artificial OU pull-back so pullbacks are priced as Scattering Trend.
    if qm["regime"] == "BOUND_SIDEWAY" and qm["r_kinetic"] >= 0.85 and qm["day_range"] >= 35.0:
        if m15["bias"] == "MUA" and h1["bias"] == "MUA" and h4["bias"] == "MUA":
            qm["regime"] = "SCATTERING_BULL"
        elif m15["bias"] == "BÁN" and h1["bias"] == "BÁN" and h4["bias"] == "BÁN":
            qm["regime"] = "SCATTERING_BEAR"

    # Update existing tracked setups (PENDING -> FILLED -> TP1_BE -> TP2/SL)
    existing_setups = load_active_setups()
    active_setups, tracker_updates = update_active_setups(existing_setups, m15_df, now_vn)

    drift_h1 = float(np.clip(h1["ema_spread"] * 0.14, -1.2, 1.2))
    drift_m15 = float(np.clip(m15["ema_spread"] * 0.28, -1.2, 1.2))
    mu_m15 = 0.65 * drift_h1 + 0.35 * drift_m15
    w_trend = float(np.clip(0.35 + (h1["adx"] / 50.0) * 0.52, 0.40, 0.70))

    paths = simulate_paths(p0, q["x0"], sigma_m15, mu_m15, w_trend, regime=qm.get("regime", "BOUND_SIDEWAY"))
    msg, is_wait, qc_specs = format_message(
        now_vn, source_label, p0, sigma_m15, vol_ratio, w_trend, m15, h1, h4, q, paths, htf_gate, qm, pivots, h1_df, tracker_updates, active_setups
    )

    # Register SINGLE optimal QC-passed setup (no DCA)
    updated_setups = register_new_setups(active_setups, qc_specs, max_active=1)
    save_active_setups(updated_setups)
    backlog_path = append_daily_backlog(now_dt, p0, htf_gate, qm)

    if args.dry_run:
        print(msg)
        print(f"\n[DRY-RUN] Backlog={backlog_path} | regime={qm['regime']} (R_K={qm['r_kinetic']}) | qm={qm['verdict']} | qc_new={len(qc_specs)} | active={len(updated_setups)}")
    else:
        send_telegram(msg, silent=is_wait)
        print(f"Sent ZEUS Quant v4.0 Unified alert! (regime={qm['regime']}, qm={qm['verdict']}, qc_new={len(qc_specs)}, active={len(updated_setups)})")


if __name__ == "__main__":
    main()
