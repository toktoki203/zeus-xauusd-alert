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


def analyze_tf(df: pd.DataFrame) -> dict:
    c = df["close"]
    ema10 = float(c.ewm(span=10, adjust=False).mean().iloc[-1])
    ema20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
    ema200 = float(c.ewm(span=200, adjust=False).mean().iloc[-1])
    sma20 = float(c.rolling(20).mean().iloc[-1])
    std20 = float(c.rolling(20).std().iloc[-1])
    price = float(c.iloc[-1])

    z20 = (price - sma20) / std20 if std20 > 0 else 0.0
    rsi = calc_rsi(c, 14)
    adx = calc_adx(df, 14)

    net_change = abs(float(c.iloc[-1] - c.iloc[-11]))
    sum_changes = float(c.diff().abs().iloc[-10:].sum())
    er10 = net_change / sum_changes if sum_changes > 0 else 0.0

    bull_votes = sum(price > ma for ma in [ema10, ema20, ema50, ema200, sma20])
    if bull_votes >= 4:
        bias, icon = "MUA", "🟢"
    elif bull_votes <= 1:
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
        "z20": z20,
        "rsi": rsi,
        "adx": adx,
        "er10": er10,
        "ema_spread": ema10 - ema20,
        "bias": bias,
        "icon": icon,
    }


def parkinson_vol(df: pd.DataFrame, window: int) -> float:
    hl = np.log(df["high"] / df["low"]).replace([np.inf, -np.inf], np.nan).dropna()
    var = (hl.tail(window) ** 2).mean() / (4 * math.log(2))
    return float(math.sqrt(max(var, 0.0)) * df["close"].iloc[-1])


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


def format_scenario_block(label: str, side: str, entry: float, sl: float, tp1: float, tp2: float, stats: dict) -> str:
    icon = "🔴" if side == "SELL" else "🟢"
    return (
        f"{icon} <b>{label}</b>\n"
        f"• Entry: <code>{entry:,.2f}</code> | SL: <code>{sl:,.2f}</code>\n"
        f"• TP1/TP2: <code>{tp1:,.2f}</code> / <code>{tp2:,.2f}</code>\n"
        f"• Fill: <code>{stats['fill']:.1f}%</code> | EV: <code>{stats['ev_usd']:+.2f}$</code> | Eff_EV: <code>{stats['eff_ev']:+.2f}$</code>"
    )


def build_scenarios(paths: np.ndarray, p0: float, sigma_m15: float, m15: dict, h1: dict, h4: dict) -> tuple[str, str, bool]:
    biases = [m15["bias"], h1["bias"], h4["bias"]]
    sell_count = biases.count("BÁN")
    buy_count = biases.count("MUA")

    sl_dist = max(round(sigma_m15 * 1.6, 1), 6.0)
    tp1_dist = round(sl_dist * 1.3, 1)
    tp2_dist = round(sl_dist * 2.0, 1)

    scenarios = []

    if sell_count >= 2:
        header = "🔴 <b>SELL BIAS — XAUUSD</b>"
        is_wait = False
        e_fast = round(p0 + sigma_m15 * 0.55, 2)
        e_core = round(max(e_fast + 2.0, max(m15["ema20"], m15["ema50"])), 2)
        e_deep = round(e_core + max(2.5, sigma_m15 * 0.65), 2)
        specs = [
            ("Sell Retest (Nhanh)", "SELL", e_fast),
            ("Sell Core (Cân bằng)", "SELL", e_core),
            ("Sell Deep (EV cao)", "SELL", e_deep),
        ]
        inv = round(e_deep + sigma_m15 * 0.5, 2)
        inv_text = f"⛔ <b>Hủy view giảm:</b> M15 đóng &gt; <code>{inv:,.2f}</code>"

    elif buy_count >= 2:
        header = "🟢 <b>BUY BIAS — XAUUSD</b>"
        is_wait = False
        e_fast = round(p0 - sigma_m15 * 0.55, 2)
        e_core = round(min(e_fast - 2.0, min(m15["ema20"], m15["ema50"])), 2)
        e_deep = round(e_core - max(2.5, sigma_m15 * 0.65), 2)
        specs = [
            ("Buy Retest (Nhanh)", "BUY", e_fast),
            ("Buy Core (Cân bằng)", "BUY", e_core),
            ("Buy Deep (EV cao)", "BUY", e_deep),
        ]
        inv = round(e_deep - sigma_m15 * 0.5, 2)
        inv_text = f"⛔ <b>Hủy view tăng:</b> M15 đóng &lt; <code>{inv:,.2f}</code>"

    else:
        # Sideways / Neutral: still compute 3 concrete edge scenarios (upper Sell x2 + lower Buy x1 or vice versa by H4)
        header = "⚪ <b>SIDEWAY / CANH BIÊN — XAUUSD</b>"
        is_wait = True
        sell_near = round(p0 + sigma_m15 * 0.75, 2)
        sell_deep = round(p0 + sigma_m15 * 1.45, 2)
        buy_near = round(p0 - sigma_m15 * 0.75, 2)
        buy_deep = round(p0 - sigma_m15 * 1.45, 2)

        if h4["bias"] == "BÁN":
            specs = [
                ("Sell Biên Trên (Nhanh)", "SELL", sell_near),
                ("Sell Biên Sâu (EV cao)", "SELL", sell_deep),
                ("Buy Quét Biên Dưới", "BUY", buy_deep),
            ]
        else:
            specs = [
                ("Buy Biên Dưới (Nhanh)", "BUY", buy_near),
                ("Buy Biên Sâu (EV cao)", "BUY", buy_deep),
                ("Sell Quét Biên Trên", "SELL", sell_deep),
            ]
        inv_text = f"📌 <b>Biên phá vỡ:</b> <code>{buy_deep:,.2f}</code> – <code>{sell_deep:,.2f}</code>"

    for label, side, entry in specs:
        if side == "SELL":
            sl = round(entry + sl_dist, 2)
            tp1 = round(entry - tp1_dist, 2)
            tp2 = round(entry - tp2_dist, 2)
        else:
            sl = round(entry - sl_dist, 2)
            tp1 = round(entry + tp1_dist, 2)
            tp2 = round(entry + tp2_dist, 2)
        stats = evaluate_barrier(paths, side, entry, sl, tp2)
        scenarios.append(format_scenario_block(label, side, entry, sl, tp1, tp2, stats))

    body = "<b>KỊCH BẢN (4h • phí 0.5$)</b>\n" + "\n\n".join(scenarios) + f"\n\n{inv_text}"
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
                   w_trend: float, m15: dict, h1: dict, h4: dict, paths: np.ndarray) -> tuple[str, bool]:
    header, plan_body, is_wait = build_scenarios(paths, p0, sigma_m15, m15, h1, h4)

    p1 = paths[:, 60]
    p2 = paths[:, 120]
    p4 = paths[:, 240]

    msg = (
        f"{header}\n"
        f"🕒 {now_vn} GMT+7 • {source_label}\n"
        f"💰 <b>Giá:</b> <code>{p0:,.2f}</code> | σM15: <code>{sigma_m15:.2f}$</code> ({vol_ratio:.2f}x)\n\n"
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
    p0 = m15["price"]

    sigma_short = parkinson_vol(m15_df, 16)
    sigma_base = parkinson_vol(m15_df, 96)
    vol_ratio = sigma_short / sigma_base if sigma_base > 0 else 1.0
    sigma_m15 = 0.55 * sigma_short + 0.45 * sigma_base

    w_trend = float(np.clip((m15["er10"] + m15["adx"] / 50.0) / 2.0, 0.30, 0.70))
    mu_m15 = float(np.clip(m15["ema_spread"] * 0.25, -2.0, 2.0))
    eq_price = float((m15["ema20"] + h1["ema20"]) / 2.0)

    paths = simulate_paths(p0, eq_price, sigma_m15, mu_m15, w_trend)
    msg, is_wait = format_message(now_vn, source_label, p0, sigma_m15, vol_ratio, w_trend, m15, h1, h4, paths)

    send_telegram(msg, silent=is_wait)
    print(f"Sent Telegram alert successfully! (silent={is_wait})")


if __name__ == "__main__":
    main()
