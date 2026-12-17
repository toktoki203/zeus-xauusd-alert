import os
import math
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import requests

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

    # 7-indicator MA vote (closer to TradingView MAs summary)
    ma_list = [hull9, ema10, ema20, sma20, ema50, ema200, kijun]
    bull_votes = sum(price > ma for ma in ma_list)
    if bull_votes >= 5:
        bias, icon = "MUA", "🟢"
    elif bull_votes <= 2:
        bias, icon = "BÁN", "🔴"
    else:
        bias, icon = "TRUNG LẬP", "⚪"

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
        "bias": bias,
        "icon": icon,
        "bull_votes": bull_votes,
    }


def parkinson_vol(df: pd.DataFrame, window: int) -> float:
    hl = np.log(df["high"] / df["low"]).replace([np.inf, -np.inf], np.nan).dropna()
    var = (hl.tail(window) ** 2).mean() / (4 * math.log(2))
    return float(math.sqrt(max(var, 0.0)) * df["close"].iloc[-1])


def solve_quantum_well(p0: float, sigma_1h: float, m15: dict, h1: dict, h4: dict, pivots: dict) -> dict:
    """Solve 1D Time-Independent Schrodinger Equation + WKB Tunneling (pure NumPy)."""
    eq_levels = [
        m15["ema10"], m15["ema20"], m15["ema50"], m15["ema200"],
        h1["ema10"], h1["ema20"], h1["ema50"], h1["sma20"],
    ]
    x0 = float(np.median(eq_levels))

    # Build grid +/- 4.2 sigma_1h around x0 (241 points -> ~3ms with numpy.linalg.eigh)
    half_span = max(30.0, 4.2 * sigma_1h)
    x = np.linspace(x0 - half_span, x0 + half_span, 241)
    dx = float(x[1] - x[0])

    # Directional potential tilt from MTF bias + MACD
    score = (m15["bull_votes"] - 3.5) + (h1["bull_votes"] - 3.5) + (h4["bull_votes"] - 3.5)
    tilt = float(np.clip(-0.015 * score, -0.08, 0.08))  # positive tilt favors lower x (bearish)

    # Identify nearest structural upper and lower barriers
    up_candidates = [v for v in [m15["kijun"], h4["kijun"], h4["ema20"], pivots["R1"], x0 + 1.1 * sigma_1h] if v > p0 + 1.5]
    dn_candidates = [v for v in [pivots["S1"], h1["kijun"], pivots["P"], x0 - 1.3 * sigma_1h] if v < p0 - 1.5]
    up_wall = float(min(up_candidates)) if up_candidates else p0 + 1.0 * sigma_1h
    dn_wall = float(max(dn_candidates)) if dn_candidates else p0 - 1.2 * sigma_1h

    V_harmonic = 0.5 * ((x - x0) / sigma_1h) ** 2
    V_tilt = tilt * (x - x0) / sigma_1h
    V_up = 1.25 * np.exp(-0.5 * ((x - up_wall) / max(2.0, 0.28 * sigma_1h)) ** 2)
    V_dn = 1.15 * np.exp(-0.5 * ((x - dn_wall) / max(2.2, 0.30 * sigma_1h)) ** 2)
    V = V_harmonic + V_tilt + V_up + V_dn

    # Tridiagonal Hamiltonian matrix
    t_hop = 0.5 * ((sigma_1h / dx) ** 2)
    H = np.diag(2.0 * t_hop + V) + np.diag(-t_hop * np.ones(len(x) - 1), 1) + np.diag(-t_hop * np.ones(len(x) - 1), -1)
    eigvals, eigvecs = np.linalg.eigh(H)

    e4 = eigvals[:4]
    probs = []
    for n in range(4):
        psi = eigvecs[:, n]
        p = (psi ** 2) / (np.sum(psi ** 2) * dx)
        probs.append(p)

    # Boltzmann weights calibrated by ADX
    t_eff = float(np.clip(m15["adx"] / 19.0, 0.65, 1.45))
    weights = np.exp(-(e4 - e4[0]) / t_eff)
    weights /= np.sum(weights)

    rho = sum(weights[n] * probs[n] for n in range(4))
    e_x = float(np.sum(x * rho) * dx)
    delta_x = float(np.sqrt(np.sum(((x - e_x) ** 2) * rho) * dx))
    e_eff = float(np.sum(weights * e4))

    peak_n0 = float(x[np.argmax(probs[0])])
    mask_dn = x < x0
    mask_up = x > x0
    node_dn_n1 = float(x[mask_dn][np.argmax(probs[1][mask_dn])])
    node_up_n1 = float(x[mask_up][np.argmax(probs[1][mask_up])])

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
        "sl_up_anti": round(max(node_up_n1, up_wall) + 1.5, 2),
        "sl_dn_anti": round(min(node_dn_n1, dn_wall) - 1.5, 2),
    }


def simulate_paths(p0: float, eq: float, sigma_m15: float, mu_m15: float, w_trend: float) -> np.ndarray:
    rng = np.random.default_rng(42)
    n_paths = 20000
    t_mins = 240
    dt_bar = 1.0 / 15.0
    n_trend = int(n_paths * w_trend)
    theta_ou = 0.18

    paths = np.zeros((n_paths, t_mins + 1))
    paths[:, 0] = p0
    z = rng.standard_normal((n_paths, t_mins))

    for t in range(t_mins):
        paths[:n_trend, t + 1] = paths[:n_trend, t] + mu_m15 * dt_bar + sigma_m15 * math.sqrt(dt_bar) * z[:n_trend, t]
        paths[n_trend:, t + 1] = (
            paths[n_trend:, t]
            + theta_ou * (eq - paths[n_trend:, t]) * dt_bar
            + sigma_m15 * math.sqrt(dt_bar) * z[n_trend:, t]
        )
    return paths


def evaluate_barrier(paths: np.ndarray, side: str, entry: float, sl: float, tp: float, fill_window: int = 90, cost: float = 0.5) -> dict:
    n_paths = paths.shape[0]
    n_filled = tp_hits = sl_hits = 0
    time_pnls = []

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
        elif t_sl < t_tp and t_sl < 999999:
            sl_hits += 1
        else:
            time_pnls.append((sub[-1] - entry) if side == "BUY" else (entry - sub[-1]))

    fill_ratio = n_filled / n_paths
    if n_filled == 0:
        return {"fill": 0.0, "p_tp": 0.0, "p_sl": 0.0, "ev_usd": 0.0, "eff_ev": 0.0}

    r_tp = abs(tp - entry)
    r_sl = abs(entry - sl)
    p_tp = tp_hits / n_filled
    p_sl = sl_hits / n_filled
    p_time = len(time_pnls) / n_filled
    e_time = float(np.mean(time_pnls)) if time_pnls else 0.0
    ev_usd = p_tp * r_tp - p_sl * r_sl + p_time * e_time - cost
    return {
        "fill": fill_ratio * 100,
        "p_tp": p_tp * 100,
        "p_sl": p_sl * 100,
        "ev_usd": ev_usd,
        "eff_ev": ev_usd * fill_ratio,
    }


def build_scenarios(paths: np.ndarray, p0: float, sigma_m15: float, m15: dict, h1: dict, h4: dict, q: dict) -> tuple[str, str, bool]:
    biases = [m15["bias"], h1["bias"], h4["bias"]]
    sell_count = biases.count("BÁN")
    buy_count = biases.count("MUA")

    min_sl = max(6.0, round(sigma_m15 * 1.45, 1))
    specs = []

    if sell_count >= 2:
        header = "🔴 <b>SELL BIAS — XAUUSD</b>"
        is_wait = False
        e_fast = round(max(p0 + sigma_m15 * 0.55, m15["ema20"]), 2)
        e_core = round(max(e_fast + 2.0, min(q["up_wall"], p0 + sigma_m15 * 1.35)), 2)
        e_deep = round(max(e_core + 2.5, q["up_wall"]), 2)
        for label, entry in [
            ("Sell Retest (Nhanh)", e_fast),
            ("Sell Core (Cân bằng)", e_core),
            ("Sell Deep (Sát Rào)", e_deep),
        ]:
            sl = round(max(q["sl_up_anti"], entry + min_sl), 2)
            tp1 = round(min(q["peak_n0"], entry - (sl - entry) * 0.9), 2)
            tp2 = round(min(q["node_dn_n1"], entry - (sl - entry) * 1.6), 2)
            specs.append((label, "SELL", entry, sl, tp1, tp2))
        inv_text = f"⛔ <b>Hủy view giảm:</b> M15 đóng &gt; <code>{q['up_wall'] + 1.0:,.2f}</code>"

    elif buy_count >= 2:
        header = "🟢 <b>BUY BIAS — XAUUSD</b>"
        is_wait = False
        e_fast = round(min(p0 - sigma_m15 * 0.55, m15["ema20"]), 2)
        e_core = round(min(e_fast - 2.0, max(q["dn_wall"], p0 - sigma_m15 * 1.35)), 2)
        e_deep = round(min(e_core - 2.5, q["dn_wall"]), 2)
        for label, entry in [
            ("Buy Retest (Nhanh)", e_fast),
            ("Buy Core (Cân bằng)", e_core),
            ("Buy Deep (Sát Sàn)", e_deep),
        ]:
            sl = round(min(q["sl_dn_anti"], entry - min_sl), 2)
            tp1 = round(max(q["peak_n0"], entry + (entry - sl) * 0.9), 2)
            tp2 = round(max(q["node_up_n1"], entry + (entry - sl) * 1.6), 2)
            specs.append((label, "BUY", entry, sl, tp1, tp2))
        inv_text = f"⛔ <b>Hủy view tăng:</b> M15 đóng &lt; <code>{q['dn_wall'] - 1.0:,.2f}</code>"

    else:
        header = "⚪ <b>SIDEWAY / GIAM GIẾNG — XAUUSD</b>"
        is_wait = True
        s1 = round(max(p0 + sigma_m15 * 0.85, q["up_wall"] - 1.5), 2)
        s2 = round(max(s1 + 2.5, q["node_up_n1"] - 1.0), 2)
        b1 = round(min(p0 - sigma_m15 * 0.85, q["node_dn_n1"]), 2)
        specs = [
            ("Sell Rào Trên", "SELL", s1, round(max(q["sl_up_anti"], s1 + min_sl), 2), round(q["peak_n0"], 2), round(q["node_dn_n1"], 2)),
            ("Sell Quét Nút n=1", "SELL", s2, round(s2 + min_sl, 2), round(q["e_x"], 2), round(q["node_dn_n1"], 2)),
            ("Buy Phản Xạ Nút Dưới", "BUY", b1, round(min(q["sl_dn_anti"], b1 - min_sl), 2), round(q["e_x"], 2), round(q["up_wall"], 2)),
        ]
        inv_text = f"📌 <b>Biên giếng lượng tử:</b> <code>{q['node_dn_n1']:,.2f}</code> – <code>{q['node_up_n1']:,.2f}</code>"

    # Evaluate EV & mark best positive Eff_EV
    evaluated = []
    for item in specs:
        label, side, entry, sl, tp1, tp2 = item
        stats = evaluate_barrier(paths, side, entry, sl, tp2)
        evaluated.append((label, side, entry, sl, tp1, tp2, stats))

    best_idx = max(range(len(evaluated)), key=lambda i: evaluated[i][6]["eff_ev"])
    blocks = []
    for idx, (label, side, entry, sl, tp1, tp2, stats) in enumerate(evaluated):
        icon = "🔴" if side == "SELL" else "🟢"
        if stats["ev_usd"] <= 0:
            tag = "⚠️ EV âm (Bỏ qua)"
        elif idx == best_idx:
            tag = "⭐ ƯU TIÊN"
        else:
            tag = "✅ Khả thi"
        blocks.append(
            f"{icon} <b>{label}</b> • {tag}\n"
            f"• Entry: <code>{entry:,.2f}</code> | SL: <code>{sl:,.2f}</code>\n"
            f"• TP1/TP2: <code>{tp1:,.2f}</code> / <code>{tp2:,.2f}</code>\n"
            f"• Fill: <code>{stats['fill']:.1f}%</code> | EV: <code>{stats['ev_usd']:+.2f}$</code> | Eff_EV: <code>{stats['eff_ev']:+.2f}$</code>"
        )

    body = "<b>KỊCH BẢN (4h • SL chống xuyên hầm)</b>\n" + "\n\n".join(blocks) + f"\n\n{inv_text}"
    return header, body, is_wait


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


def format_message(now_vn: str, source_label: str, p0: float, sigma_m15: float, vol_ratio: float,
                   w_trend: float, m15: dict, h1: dict, h4: dict, q: dict, paths: np.ndarray) -> tuple[str, bool]:
    header, plan_body, is_wait = build_scenarios(paths, p0, sigma_m15, m15, h1, h4, q)

    p1 = paths[:, 60]
    p2 = paths[:, 120]
    p4 = paths[:, 240]

    msg = (
        f"{header}\n"
        f"🕒 {now_vn} GMT+7 • {source_label}\n"
        f"💰 <b>Giá:</b> <code>{p0:,.2f}</code> | σM15: <code>{sigma_m15:.2f}$</code> ({vol_ratio:.2f}x)\n\n"
        f"⚛️ <b>LƯỢNG TỬ (Schrödinger + WKB)</b>\n"
        f"• Kỳ vọng ⟨x⟩: <code>{q['e_x']:,.2f}</code> ± <code>{q['delta_x']:.1f}$</code> (n0: {q['w0']:.0f}% | n1: {q['w1']:.0f}%)\n"
        f"• Đỉnh n=0: <code>{q['peak_n0']:,.2f}</code> | Nút n=1: <code>{q['node_dn_n1']:,.2f}</code> / <code>{q['node_up_n1']:,.2f}</code>\n"
        f"• Xuyên hầm trên: <code>{q['t_up']:.1f}%</code> | Phản xạ sàn: <code>{q['r_dn']:.1f}%</code>\n\n"
        f"{plan_body}\n\n"
        f"<b>ĐA KHUNG</b>\n"
        f"{m15['icon']} M15 <b>{m15['bias']}</b> | {h1['icon']} H1 <b>{h1['bias']}</b> | {h4['icon']} H4 <b>{h4['bias']}</b>\n"
        f"RSI <code>{m15['rsi']:.1f}</code> • ADX <code>{m15['adx']:.1f}</code> • Z20 <code>{m15['z20']:+.2f}</code> • ER <code>{m15['er10']:.2f}</code>\n"
        f"EMA10/20/50/200: <code>{m15['ema10']:.1f}/{m15['ema20']:.1f}/{m15['ema50']:.1f}/{m15['ema200']:.1f}</code>\n\n"
        f"<b>MONTE CARLO</b> <i>(Trend {w_trend*100:.0f}% / OU {(1-w_trend)*100:.0f}%)</i>\n"
        f"1h: <code>{np.mean(p1):,.2f}</code> [{np.percentile(p1,16):,.1f}–{np.percentile(p1,84):,.1f}]\n"
        f"2h: <code>{np.mean(p2):,.2f}</code> [{np.percentile(p2,16):,.1f}–{np.percentile(p2,84):,.1f}]\n"
        f"4h: <code>{np.mean(p4):,.2f}</code> [{np.percentile(p4,16):,.1f}–{np.percentile(p4,84):,.1f}]"
    )
    return msg, is_wait


def main():
    now_vn = datetime.now(VN_TZ).strftime("%H:%M %d/%m")
    m15_df, h1_df, h4_df, source_label = get_candles()

    m15 = analyze_tf(m15_df)
    h1 = analyze_tf(h1_df)
    h4 = analyze_tf(h4_df)
    pivots = calc_fib_pivots(h1_df)
    p0 = m15["price"]

    sigma_short = parkinson_vol(m15_df, 16)
    sigma_base = parkinson_vol(m15_df, 96)
    vol_ratio = sigma_short / sigma_base if sigma_base > 0 else 1.0
    # Stabilized blend (caps post-news spike distortion so SL/TP stay calibrated)
    sigma_m15 = 0.50 * min(sigma_short, sigma_base * 1.45) + 0.50 * sigma_base
    sigma_1h = sigma_m15 * 2.0

    q = solve_quantum_well(p0, sigma_1h, m15, h1, h4, pivots)

    w_trend = float(np.clip((m15["er10"] + m15["adx"] / 50.0) / 2.0, 0.30, 0.70))
    mu_m15 = float(np.clip(m15["ema_spread"] * 0.25, -1.8, 1.8))
    paths = simulate_paths(p0, q["x0"], sigma_m15, mu_m15, w_trend)

    msg, is_wait = format_message(now_vn, source_label, p0, sigma_m15, vol_ratio, w_trend, m15, h1, h4, q, paths)

    send_telegram(msg, silent=is_wait)
    print(f"Sent Quantum ZEUS alert successfully! (silent={is_wait})")


if __name__ == "__main__":
    main()
