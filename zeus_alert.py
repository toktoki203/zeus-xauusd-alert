import os
import math
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import requests

# Timezone Vietnam (GMT+7)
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
    df = df.sort_values("datetime").reset_index(drop=True)
    return df


def fetch_yfinance(ticker: str, interval: str, period: str) -> pd.DataFrame:
    """Fallback using yfinance (GC=F gold futures proxy; no API key required)."""
    import yfinance as yf

    df = yf.download(ticker, interval=interval, period=period, progress=False, auto_adjust=False)
    if df.empty:
        raise RuntimeError(f"yfinance empty data for {ticker} {interval}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close"})
    df = df[["open", "high", "low", "close"]].dropna().reset_index()
    return df


def get_candles():
    """Prefer Twelve Data XAU/USD if API key is provided; fallback to yfinance GC=F."""
    td_key = os.getenv("TWELVEDATA_API_KEY", "").strip()
    if td_key:
        m15 = fetch_twelvedata("XAU/USD", "15min", 250, td_key)
        h1 = fetch_twelvedata("XAU/USD", "1h", 250, td_key)
        h4 = fetch_twelvedata("XAU/USD", "4h", 250, td_key)
        source_label = "XAU/USD Spot (Twelve Data)"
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
        source_label = "GC=F Proxy (yfinance — thêm TWELVEDATA_API_KEY để lấy giá Spot)"
    return m15, h1, h4, source_label


def calc_rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1])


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
    adx = dx.ewm(alpha=1 / period, adjust=False).mean()
    return float(adx.iloc[-1])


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

    # Efficiency Ratio (10)
    net_change = abs(float(c.iloc[-1] - c.iloc[-11]))
    sum_changes = float(c.diff().abs().iloc[-10:].sum())
    er10 = net_change / sum_changes if sum_changes > 0 else 0.0

    # Simple multi-MA vote
    bull_votes = sum(price > ma for ma in [ema10, ema20, ema50, ema200, sma20])
    if bull_votes >= 4:
        bias = "MUA"
    elif bull_votes <= 1:
        bias = "BÁN"
    else:
        bias = "TRUNG LẬP"

    return {
        "price": price,
        "ema10": ema10,
        "ema20": ema20,
        "ema50": ema50,
        "ema200": ema200,
        "sma20": sma20,
        "std20": std20,
        "z20": z20,
        "rsi": rsi,
        "adx": adx,
        "er10": er10,
        "ema_spread": ema10 - ema20,
        "bias": bias,
    }


def parkinson_vol(df: pd.DataFrame, window: int) -> float:
    hl = np.log(df["high"] / df["low"]).replace([np.inf, -np.inf], np.nan).dropna()
    var = (hl.tail(window) ** 2).mean() / (4 * math.log(2))
    return float(math.sqrt(max(var, 0.0)) * df["close"].iloc[-1])


def run_monte_carlo(p0: float, eq: float, sigma_m15: float, mu_m15: float, w_trend: float) -> dict:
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

    out = {}
    for hrs in [1, 2, 4]:
        p_end = paths[:, hrs * 60]
        out[hrs] = {
            "mean": float(np.mean(p_end)),
            "p16": float(np.percentile(p_end, 16)),
            "p84": float(np.percentile(p_end, 84)),
            "p025": float(np.percentile(p_end, 2.5)),
            "p975": float(np.percentile(p_end, 97.5)),
        }
    return out


def eval_ev(p0: float, sigma_m15: float, mu_m15: float, w_trend: float, m15_info: dict, h1_info: dict, h4_info: dict):
    """Build simple actionable pullback plan based on MTF bias."""
    biases = [m15_info["bias"], h1_info["bias"], h4_info["bias"]]
    sell_count = biases.count("BÁN")
    buy_count = biases.count("MUA")

    sl_dist = max(round(sigma_m15 * 1.8, 1), 6.0)
    tp_dist = round(sl_dist * 2.0, 1)

    if sell_count >= 2:
        entry = round(max(m15_info["ema20"], m15_info["ema50"]), 2)
        if entry < p0 + 1.0:
            entry = round(p0 + sigma_m15 * 0.8, 2)
        sl = round(entry + sl_dist, 2)
        tp = round(entry - tp_dist, 2)
        inv = round(max(m15_info["ema20"], m15_info["sma20"]) + sigma_m15 * 0.8, 2)
        return f"SELL PULLBACK @ <code>{entry:.2f}</code>\nSL: <code>{sl:.2f}</code> | TP: <code>{tp:.2f}</code> (R:R 1:2.0)\nHủy view giảm nếu M15 đóng &gt; <code>{inv:.2f}</code>"
    elif buy_count >= 2:
        entry = round(min(m15_info["ema20"], m15_info["ema50"]), 2)
        if entry > p0 - 1.0:
            entry = round(p0 - sigma_m15 * 0.8, 2)
        sl = round(entry - sl_dist, 2)
        tp = round(entry + tp_dist, 2)
        inv = round(min(m15_info["ema20"], m15_info["sma20"]) - sigma_m15 * 0.8, 2)
        return f"BUY PULLBACK @ <code>{entry:.2f}</code>\nSL: <code>{sl:.2f}</code> | TP: <code>{tp:.2f}</code> (R:R 1:2.0)\nHủy view tăng nếu M15 đóng &lt; <code>{inv:.2f}</code>"
    else:
        return f"WAIT / TRUNG LẬP (3 khung chưa đồng pha)\nCanh biên M15 SMA20 <code>{m15_info['sma20']:.2f}</code> ± <code>{sl_dist:.1f}</code>"


def send_telegram(message: str):
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": message,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    r = requests.post(url, json=payload, timeout=20)
    r.raise_for_status()


def main():
    now_vn = datetime.now(VN_TZ).strftime("%H:%M %d/%m/%Y")
    m15_df, h1_df, h4_df, source_label = get_candles()

    m15 = analyze_tf(m15_df)
    h1 = analyze_tf(h1_df)
    h4 = analyze_tf(h4_df)
    p0 = m15["price"]

    sigma_short = parkinson_vol(m15_df, 16)
    sigma_base = parkinson_vol(m15_df, 96)
    vol_ratio = sigma_short / sigma_base if sigma_base > 0 else 1.0
    sigma_m15 = 0.55 * sigma_short + 0.45 * sigma_base

    # Weight trend vs OU based on ADX & ER
    w_trend = float(np.clip((m15["er10"] + m15["adx"] / 50.0) / 2.0, 0.30, 0.70))
    mu_m15 = float(np.clip(m15["ema_spread"] * 0.25, -2.0, 2.0))
    eq_price = float((m15["ema20"] + h1["ema20"]) / 2.0)

    mc = run_monte_carlo(p0, eq_price, sigma_m15, mu_m15, w_trend)
    plan_text = eval_ev(p0, sigma_m15, mu_m15, w_trend, m15, h1, h4)

    msg = (
        f"⚡ <b>ZEUS QUANT — XAUUSD ({now_vn} GMT+7)</b>\n"
        f"<i>Nguồn: {source_label}</i>\n\n"
        f"💰 <b>Giá hiện tại:</b> <code>{p0:,.2f}</code>\n"
        f"📊 <b>Đa khung:</b> M15 <b>{m15['bias']}</b> | H1 <b>{h1['bias']}</b> | H4 <b>{h4['bias']}</b>\n"
        f"• M15: RSI <code>{m15['rsi']:.1f}</code> | ADX <code>{m15['adx']:.1f}</code> | Z20 <code>{m15['z20']:+.2f}</code> | ER10 <code>{m15['er10']:.2f}</code>\n"
        f"• Biến động: σM15 <code>{sigma_m15:.2f}</code> | Vol Ratio <code>{vol_ratio:.2f}x</code>\n"
        f"• M15 EMA10/20/50/200: <code>{m15['ema10']:.1f} / {m15['ema20']:.1f} / {m15['ema50']:.1f} / {m15['ema200']:.1f}</code>\n\n"
        f"🎲 <b>Monte Carlo (wTrend {w_trend*100:.0f}% / OU {(1-w_trend)*100:.0f}%):</b>\n"
        f"• <b>1h:</b> E[P] <code>{mc[1]['mean']:.2f}</code> | 68% [<code>{mc[1]['p16']:.2f}–{mc[1]['p84']:.2f}</code>]\n"
        f"• <b>2h:</b> E[P] <code>{mc[2]['mean']:.2f}</code> | 68% [<code>{mc[2]['p16']:.2f}–{mc[2]['p84']:.2f}</code>]\n"
        f"• <b>4h:</b> E[P] <code>{mc[4]['mean']:.2f}</code> | 68% [<code>{mc[4]['p16']:.2f}–{mc[4]['p84']:.2f}</code>]\n\n"
        f"🎯 <b>Kế hoạch gợi ý:</b>\n{plan_text}"
    )

    send_telegram(msg)
    print("Sent Telegram alert successfully!")


if __name__ == "__main__":
    main()