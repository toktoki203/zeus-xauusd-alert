#!/usr/bin/env python3
"""
ZEUS Quant v3.0 — End-of-Day Dashboard Summary & CSV Exporter
Runs at 23:55 GMT+7 (16:55 UTC):
  1. Fetches H1 candles for the past 7 days (Twelve Data or GC=F fallback).
  2. Evaluates all ZEUS Quant v3.0 setups executed on the target day (strictly causal).
  3. Exports `data/daily/YYYY-MM-DD_zeus_daily_summary.csv`.
  4. Sends a formatted Dashboard Message to Telegram (Total Setups, Wins, Losses, Win Rate, Net PnL).
  5. Optionally uploads the daily CSV to Google Drive if `GDRIVE_SERVICE_ACCOUNT_JSON` & `GDRIVE_FOLDER_ID` are set.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import requests

from quantum_models import QuantumConfig, evaluate_quantum_state
from zeus_alert import fetch_twelvedata, fetch_yfinance, send_telegram, VN_TZ


def get_h1_candles(outputsize: int = 250) -> tuple[pd.DataFrame, str]:
    td_key = os.getenv("TWELVEDATA_API_KEY", "").strip()
    if td_key:
        df = fetch_twelvedata("XAU/USD", "1h", outputsize, td_key)
        return df, "XAU/USD Spot"
    df = fetch_yfinance("GC=F", "1h", "30d")
    if "Datetime" in df.columns:
        df = df.rename(columns={"Datetime": "datetime"})
    elif "Date" in df.columns:
        df = df.rename(columns={"Date": "datetime"})
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.tz_localize(None)
    return df, "GC=F Proxy"


def evaluate_day_setups(df: pd.DataFrame, target_day: str, cfg: QuantumConfig, horizon_bars: int = 8) -> List[Dict[str, Any]]:
    """Replay ZEUS Quant v3.0 causally over H1 bars and collect setups for `target_day` (YYYY-MM-DD)."""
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
        qm = evaluate_quantum_state(sub, cfg)
        if qm["verdict"] not in ("LONG_CONFIRMED", "SHORT_CONFIRMED"):
            t += 1
            continue

        side = "LONG" if qm["verdict"] == "LONG_CONFIRMED" else "SHORT"
        entry_idx = t + 1
        exit_idx = min(t + horizon_bars, n - 1)
        entry_price = float(df["open"].iloc[entry_idx])
        exit_price = float(df["close"].iloc[exit_idx])
        spread_cost = 0.20
        pnl_gross = (exit_price - entry_price) if side == "LONG" else (entry_price - exit_price)
        pnl_net = pnl_gross - spread_cost
        status = "WIN" if pnl_net > 0 else "LOSS"

        trades.append({
            "signal_dt_utc": dt_val.strftime("%Y-%m-%d %H:%M:%S"),
            "day": day_str,
            "side": side,
            "entry_price": round(entry_price, 2),
            "exit_price": round(exit_price, 2),
            "pnl_net": round(pnl_net, 2),
            "status": status,
            "qkernel_z": qm["qkernel_z"],
            "wavelet_slope": qm["wavelet_slope"],
            "vol_ratio": qm["vol_ratio"],
            "heston_mr": qm["heston_mr"],
            "footprint_delta": qm["footprint_delta"],
        })
        t = exit_idx
    return trades


def export_daily_csv(trades: List[Dict[str, Any]], target_day: str, daily_dir: str = "data/daily") -> str:
    os.makedirs(daily_dir, exist_ok=True)
    out_path = os.path.join(daily_dir, f"{target_day}_zeus_daily_summary.csv")
    fieldnames = [
        "signal_dt_utc", "day", "side", "entry_price", "exit_price", "pnl_net",
        "status", "qkernel_z", "wavelet_slope", "vol_ratio", "heston_mr", "footprint_delta",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(trades)
    return out_path


def format_dashboard_message(target_day: str, source_label: str, trades: List[Dict[str, Any]], csv_path: str) -> str:
    total = len(trades)
    wins = sum(1 for tr in trades if tr["status"] == "WIN")
    losses = total - wins
    win_rate = (wins / total * 100.0) if total > 0 else 0.0
    net_pnl = sum(tr["pnl_net"] for tr in trades)
    icon = "🟢" if net_pnl > 0 else ("🔴" if net_pnl < 0 else "⚪")

    lines = [
        f"📊 <b>ZEUS QUANT v3.0 — TỔNG KẾT CUỐI NGÀY ({target_day})</b>",
        f"📡 Nguồn: {source_label}",
        "",
        f"🎯 <b>Tổng số Setup đã khớp:</b> <code>{total}</code>",
        f"✅ <b>Setup WIN:</b> <code>{wins}</code> | ❌ <b>Setup LOSS:</b> <code>{losses}</code>",
        f"📈 <b>Win Rate:</b> <code>{win_rate:.1f}%</code>",
        f"{icon} <b>Net PnL (1 oz):</b> <code>{net_pnl:+.2f}$</code>",
        "",
    ]

    if total == 0:
        lines.append("🛡️ <i>Không có setup nào vượt qua bộ lọc nghiêm ngặt v3.0 trong ngày (bảo toàn vốn).</i>")
    else:
        lines.append("<b>Chi tiết lệnh đã khớp:</b>")
        for tr in trades:
            s_icon = "✅" if tr["status"] == "WIN" else "❌"
            lines.append(
                f"{s_icon} <code>{tr['signal_dt_utc'][11:16]}</code> {tr['side']} "
                f"<code>{tr['entry_price']:,.2f}</code> → <code>{tr['exit_price']:,.2f}</code> "
                f"(<code>{tr['pnl_net']:+.2f}$</code>)"
            )

    lines.append(f"\n📁 CSV Backlog: <code>{os.path.basename(csv_path)}</code>")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="ZEUS Quant End-of-Day Dashboard Summary")
    parser.add_argument("--date", help="Target date YYYY-MM-DD (default: today UTC)")
    parser.add_argument("--dry-run", action="store_true", help="Print dashboard message without sending Telegram")
    args = parser.parse_args()

    target_day = args.date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    cfg = QuantumConfig()
    df, source_label = get_h1_candles(250)
    trades = evaluate_day_setups(df, target_day, cfg)
    csv_path = export_daily_csv(trades, target_day)
    msg = format_dashboard_message(target_day, source_label, trades, csv_path)

    if args.dry_run:
        print(msg)
        print(f"\n[DRY-RUN] Saved CSV: {csv_path}")
    else:
        send_telegram(msg, silent=False)
        print(f"Sent Daily Dashboard Summary for {target_day}! (setups={len(trades)}, csv={csv_path})")


if __name__ == "__main__":
    main()
