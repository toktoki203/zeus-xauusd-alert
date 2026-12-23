#!/usr/bin/env python3
"""
ZEUS Quant v6.0 — End-of-Day Dashboard Summary & CSV Exporter
Runs at 23:55 GMT+7 (16:55 UTC):
  1. Reads closed setups logged by `setup_tracker` in `data/daily/YYYY-MM-DD_trade_log.csv` (if present)
     and also evaluates causal H1/M15 v6.0 setups for completeness.
  2. Exports consolidated `data/daily/YYYY-MM-DD_zeus_daily_summary.csv`.
  3. Sends a formatted Dashboard Message to Telegram (Total Setups, Wins, Losses, Win Rate, Net R & USD).
"""

from __future__ import annotations

import argparse
import csv
import os
from datetime import datetime, timezone
from typing import Any, Dict, List
from zoneinfo import ZoneInfo

import pandas as pd

from quantum_models import QuantumConfig, evaluate_quantum_state
from setup_tracker import load_tracker_state
from zeus_alert import fetch_twelvedata, fetch_yfinance, send_telegram

VN = ZoneInfo("Asia/Ho_Chi_Minh")


def get_h1_candles(outputsize: int = 250) -> tuple[pd.DataFrame, str]:
    td_key = os.getenv("TWELVEDATA_API_KEY", "").strip()
    if td_key:
        df = fetch_twelvedata("XAU/USD", "1h", outputsize, td_key)
        return df, "Twelve Data XAU/USD (không phải OANDA)"
    df = fetch_yfinance("GC=F", "1h", "30d")
    if "Datetime" in df.columns:
        df = df.rename(columns={"Datetime": "datetime"})
    elif "Date" in df.columns:
        df = df.rename(columns={"Date": "datetime"})
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.tz_localize(None)
    return df, "Yahoo Finance GC=F (proxy)"


def load_tracked_day_trades(target_day: str, daily_dir: str = "data/daily") -> List[Dict[str, Any]]:
    log_path = os.path.join(daily_dir, f"{target_day}_trade_log.csv")
    if not os.path.exists(log_path):
        return []
    rows: List[Dict[str, Any]] = []
    with open(log_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pnl_r = float(row.get("pnl_r") or 0.0)
            pnl_usd_raw = row.get("pnl_usd_001lot")
            pnl_usd = float(pnl_usd_raw) if pnl_usd_raw not in (None, "", "None") else None
            rows.append({
                "signal_dt_utc": str(row.get("opened_at") or ""),
                "day": target_day,
                "symbol": str(row.get("symbol") or "XAUUSD"),
                "side": str(row.get("side") or ""),
                "regime": str(row.get("regime") or ""),
                "zone_tag": str(row.get("zone_tag") or ""),
                "entry_price": float(row.get("entry") or 0.0),
                "exit_price": float(row.get("exit_price") or 0.0),
                "pnl_r": round(pnl_r, 2),
                "pnl_net": round(pnl_usd, 2) if pnl_usd is not None else round(pnl_r, 2),
                "outcome": str(row.get("outcome") or ""),
                "status": "WIN" if pnl_r > 0 else "LOSS",
            })
    return rows


def evaluate_day_setups(df: pd.DataFrame, target_day: str, cfg: QuantumConfig, horizon_bars: int = 8) -> List[Dict[str, Any]]:
    """Replay ZEUS Quant v6.0 causally over closed H1 bars and collect setups for `target_day` (YYYY-MM-DD)."""
    trades: List[Dict[str, Any]] = []
    n = len(df)
    warmup = max(cfg.heston_window, cfg.kernel_lookback, cfg.heatmap_window, 50)
    t = warmup
    while t < n - horizon_bars - 1:
        dt_val = pd.to_datetime(df["datetime"].iloc[t])
        day_str = dt_val.strftime("%Y-%m-%d")
        if day_str < target_day:
            t += 1
            continue
        if day_str > target_day:
            break

        sub = df.iloc[: t + 1]
        qm = evaluate_quantum_state(sub, sub, cfg)
        if qm["verdict"] not in ("LONG_CONFIRMED", "SHORT_CONFIRMED"):
            t += 1
            continue

        side = "BUY" if qm["verdict"] == "LONG_CONFIRMED" else "SELL"
        entry_idx = t + 1
        exit_idx = min(t + horizon_bars, n - 1)
        entry_price = float(df["open"].iloc[entry_idx])
        exit_price = float(df["close"].iloc[exit_idx])
        spread_cost = 0.60
        risk = max(float(qm.get("atr14") or 5.0), 2.5)
        pnl_gross = (exit_price - entry_price) if side == "BUY" else (entry_price - exit_price)
        pnl_net = pnl_gross - spread_cost
        pnl_r = pnl_net / risk
        status = "WIN" if pnl_net > 0 else "LOSS"

        trades.append({
            "signal_dt_utc": dt_val.strftime("%Y-%m-%d %H:%M:%S"),
            "day": day_str,
            "symbol": "XAUUSD",
            "side": side,
            "regime": qm["regime"],
            "zone_tag": "H1_REPLAY",
            "entry_price": round(entry_price, 2),
            "exit_price": round(exit_price, 2),
            "pnl_r": round(pnl_r, 2),
            "pnl_net": round(pnl_net, 2),
            "outcome": "REPLAY_8H",
            "status": status,
        })
        t = exit_idx
    return trades


def export_daily_csv(trades: List[Dict[str, Any]], target_day: str, daily_dir: str = "data/daily") -> str:
    os.makedirs(daily_dir, exist_ok=True)
    out_path = os.path.join(daily_dir, f"{target_day}_zeus_daily_summary.csv")
    fieldnames = [
        "signal_dt_utc",
        "day",
        "symbol",
        "side",
        "regime",
        "zone_tag",
        "entry_price",
        "exit_price",
        "pnl_r",
        "pnl_net",
        "outcome",
        "status",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for tr in trades:
            writer.writerow({k: tr.get(k) for k in fieldnames})
    return out_path


def format_dashboard_message(
    target_day: str,
    source_label: str,
    trades: List[Dict[str, Any]],
    csv_path: str,
    mode_label: str = "Tracked Live",
    open_count: int = 0,
) -> str:
    total = len(trades)
    wins = sum(1 for tr in trades if tr["status"] == "WIN")
    losses = total - wins
    win_rate = (wins / total * 100.0) if total > 0 else 0.0
    net_r = sum(float(tr.get("pnl_r", 0.0)) for tr in trades)
    net_usd = sum(float(tr.get("pnl_net", 0.0)) for tr in trades if tr.get("symbol") == "XAUUSD")
    icon = "🟢" if net_r > 0 else ("🔴" if net_r < 0 else "⚪")

    lines = [
        f"📊 <b>ZEUS QUANT v6.0 — TỔNG KẾT CUỐI NGÀY ({target_day})</b>",
        f"📡 Nguồn: {source_label} • <i>{mode_label}</i>",
        "",
        f"🎯 <b>Tổng Setup đã đóng:</b> <code>{total}</code> (Đang giữ qua phiên: <code>{open_count}</code>)",
        f"✅ <b>WIN:</b> <code>{wins}</code> | ❌ <b>LOSS:</b> <code>{losses}</code> | 📈 <b>WR:</b> <code>{win_rate:.1f}%</code>",
        f"{icon} <b>Net PnL:</b> <code>{net_r:+.2f}R</code> (XAUUSD 0.01 lot: <code>{net_usd:+.2f}$</code>)",
        "",
    ]

    if total == 0:
        lines.append("🛡️ <i>Không có setup nào đóng trong ngày (bảo toàn vốn / lệnh đang chạy).</i>")
    else:
        lines.append("<b>Chi tiết lệnh:</b>")
        for tr in trades[-10:]:
            s_icon = "✅" if tr["status"] == "WIN" else "❌"
            sym = tr.get("symbol", "XAUUSD")
            usd_s = f" | {tr['pnl_net']:+.2f}$" if sym == "XAUUSD" else ""
            lines.append(
                f"{s_icon} [{sym}] {tr['side']} <code>{tr['entry_price']:,.2f}</code> → "
                f"<code>{tr['exit_price']:,.2f}</code> (<code>{tr.get('pnl_r', 0):+.2f}R{usd_s}</code>)"
            )

    lines.append(f"\n📁 CSV Backlog: <code>{os.path.basename(csv_path)}</code>")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="ZEUS Quant v6.0 End-of-Day Dashboard Summary")
    parser.add_argument("--date", help="Target date YYYY-MM-DD (default: today VN)")
    parser.add_argument("--dry-run", action="store_true", help="Print dashboard message without sending Telegram")
    args = parser.parse_args()

    target_day = args.date or datetime.now(VN).strftime("%Y-%m-%d")
    tracked = load_tracked_day_trades(target_day)
    tracker_state = load_tracker_state()
    open_count = sum(len(v) for v in tracker_state.values())

    if tracked:
        trades = tracked
        source_label = "ZEUS v6.0 Active Tracker (M15 Closed)"
        mode_label = "Live Setup Tracker"
    else:
        cfg = QuantumConfig()
        df, source_label = get_h1_candles(250)
        trades = evaluate_day_setups(df, target_day, cfg)
        mode_label = "Causal H1 Replay"

    csv_path = export_daily_csv(trades, target_day)
    msg = format_dashboard_message(target_day, source_label, trades, csv_path, mode_label=mode_label, open_count=open_count)

    if args.dry_run:
        print(msg)
        print(f"\n[DRY-RUN] Saved CSV: {csv_path}")
    else:
        send_telegram(msg, silent=False)
        print(f"Sent Daily Dashboard Summary for {target_day}! (setups={len(trades)}, open={open_count}, csv={csv_path})")


if __name__ == "__main__":
    main()
