"""
ZEUS Quant v6.0 — ICT AMD (Accumulation -> Manipulation -> Distribution) Snapshot Renderer
Generates high-DPI dark-theme PNG chart for Telegram `sendPhoto` at Day Open & Session Opens.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

from quantum_models import _ema_np


def render_amd_snapshot(
    m15_df: pd.DataFrame,
    qm: Dict[str, Any],
    paths: np.ndarray,
    setup: Optional[Dict[str, Any]],
    session_title: str,
    now_vn: str,
    source_label: str,
    out_path: str = "data/amd_snapshot.png",
) -> str:
    """
    Render a crisp AMD Forecast Snapshot (48 closed M15 bars + 16-bar 4h Distribution forecast cone).
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df = m15_df.tail(48).reset_index(drop=True)
    n = len(df)
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)

    c_full = m15_df["close"].to_numpy(dtype=np.float64)
    ema10 = _ema_np(c_full, 10)[-n:]
    ema20 = _ema_np(c_full, 20)[-n:]

    smc = qm["smc"]
    p0 = float(c[-1])

    fut_x = np.array([n - 1, n + 3, n + 7, n + 11, n + 15], dtype=np.float64)
    fut_cols = [0, 60, 120, 180, 240]
    fut_mean = np.array([float(np.mean(paths[:, idx])) for idx in fut_cols])
    fut_p16 = np.array([float(np.percentile(paths[:, idx], 16)) for idx in fut_cols])
    fut_p84 = np.array([float(np.percentile(paths[:, idx], 84)) for idx in fut_cols])

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(12.5, 6.8), dpi=150)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0f172a")

    offset = max(0, len(m15_df) - n)
    a_x0 = max(0, smc["acc_start_idx"] - offset)
    a_x1 = max(a_x0 + 4, min(n - 2, smc["acc_end_idx"] - offset))
    acc_lo, acc_hi, acc_eq = smc["acc_lo"], smc["acc_hi"], smc["acc_eq"]

    rect_a = patches.Rectangle(
        (a_x0, acc_lo),
        a_x1 - a_x0,
        max(acc_hi - acc_lo, 0.5),
        linewidth=1.2,
        edgecolor="#38bdf8",
        facecolor="#0284c7",
        alpha=0.14,
        zorder=1,
    )
    ax.add_patch(rect_a)
    ax.plot([a_x0, a_x1], [acc_eq, acc_eq], color="#38bdf8", linestyle=":", linewidth=1.0, alpha=0.8)
    ax.text(
        a_x0 + 0.5,
        acc_hi + 0.6,
        f"A • ACCUMULATION ({acc_lo:,.1f}–{acc_hi:,.1f})",
        color="#7dd3fc",
        fontsize=8.5,
        fontweight="bold",
        va="bottom",
    )

    ax.axhline(smc["pool_hi"], color="#f87171", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.axhline(smc["pool_lo"], color="#4ade80", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.text(0.4, smc["pool_hi"] + 0.4, f"BSL 24h Pool ({smc['pool_hi']:,.2f})", color="#fca5a5", fontsize=7.5)
    ax.text(0.4, smc["pool_lo"] - 1.2, f"SSL 24h Pool ({smc['pool_lo']:,.2f})", color="#86efac", fontsize=7.5)

    for i in range(n):
        bull = c[i] >= o[i]
        col = "#22c55e" if bull else "#ef4444"
        ax.plot([i, i], [l[i], h[i]], color=col, linewidth=1.1, zorder=3)
        body_lo = min(o[i], c[i])
        body_h = max(abs(c[i] - o[i]), 0.15)
        ax.add_patch(patches.Rectangle((i - 0.32, body_lo), 0.64, body_h, facecolor=col, edgecolor=col, zorder=4))

    ax.plot(range(n), ema10, color="#22d3ee", linewidth=1.3, alpha=0.9, label="M15 EMA10", zorder=5)
    ax.plot(range(n), ema20, color="#f59e0b", linewidth=1.3, alpha=0.85, label="M15 EMA20", zorder=5)

    manip_x = max(a_x1, n - 8)
    ax.scatter([manip_x], [smc["manip_level"]], color="#facc15", s=65, zorder=6, marker="D")
    ax.annotate(
        f"M • {smc['manip_dir']}",
        xy=(manip_x, smc["manip_level"]),
        xytext=(max(2, manip_x - 10), smc["manip_level"] + (3.2 if smc["manip_level"] >= acc_eq else -4.2)),
        color="#fde047",
        fontsize=8.2,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#facc15", lw=1.0),
        zorder=7,
    )

    ax.fill_between(fut_x, fut_p16, fut_p84, color="#a855f7", alpha=0.18, label="D • 68% Band (4h)")
    ax.plot(fut_x, fut_mean, color="#c084fc", linewidth=2.2, linestyle="-", marker="o", markersize=4, label="D • E[P] (1h→4h)", zorder=6)
    ax.text(fut_x[-1] - 0.5, fut_mean[-1] + 1.2, f"D 4h: {fut_mean[-1]:,.1f}", color="#e9d5ff", fontsize=8.3, fontweight="bold", ha="right", va="bottom")

    if setup:
        s_entry, s_sl, s_tp1, s_tp2 = setup["entry"], setup["sl"], setup["tp1"], setup["tp2"]
        x_proj_start = n - 2
        x_proj_end = fut_x[-1] + 2.0
        ax.hlines(s_entry, x_proj_start, x_proj_end, colors="#facc15", linestyles="-", linewidth=1.6, zorder=6)
        ax.hlines(s_sl, x_proj_start, x_proj_end, colors="#ef4444", linestyles="--", linewidth=1.4, zorder=6)
        ax.hlines(s_tp1, x_proj_start, x_proj_end, colors="#38bdf8", linestyles="--", linewidth=1.4, zorder=6)
        ax.hlines(s_tp2, x_proj_start, x_proj_end, colors="#22c55e", linestyles="--", linewidth=1.6, zorder=6)

        ax.text(x_proj_end + 0.3, s_entry, f"IN {s_entry:,.2f} ({setup['zone_tag']})", color="#fde047", fontsize=8, fontweight="bold", va="center")
        ax.text(x_proj_end + 0.3, s_sl, f"SL* {s_sl:,.2f}", color="#fca5a5", fontsize=8, fontweight="bold", va="center")
        ax.text(x_proj_end + 0.3, s_tp1, f"TP1 {s_tp1:,.2f} (40%→BE)", color="#7dd3fc", fontsize=8, fontweight="bold", va="center")
        ax.text(x_proj_end + 0.3, s_tp2, f"TP2 {s_tp2:,.2f} (Swing)", color="#86efac", fontsize=8, fontweight="bold", va="center")

    all_y = list(h) + list(l) + list(fut_p84) + list(fut_p16) + [smc["pool_hi"], smc["pool_lo"]]
    if setup:
        all_y += [setup["sl"], setup["tp2"]]
    y_min, y_max = min(all_y), max(all_y)
    pad_y = max(2.5, (y_max - y_min) * 0.13)
    ax.set_ylim(y_min - pad_y, y_max + pad_y)
    ax.set_xlim(-1, fut_x[-1] + 16.5)
    ax.grid(True, linestyle=":", color="#1e293b", alpha=0.9)
    ax.axvline(n - 0.5, color="#64748b", linestyle="-.", linewidth=1.0, alpha=0.7)
    ax.text(n - 0.2, y_max + pad_y * 0.60, "HIỆN TẠI → DỰ BÁO 4H", color="#94a3b8", fontsize=7.5, fontweight="bold")

    tick_idx = [0, 12, 24, 36, n - 1]
    if "datetime" in df.columns:
        tick_lbl = [str(df["datetime"].iloc[i])[11:16] for i in tick_idx]
    elif "dt" in df.columns:
        tick_lbl = [str(df["dt"].iloc[i])[11:16] for i in tick_idx]
    else:
        tick_lbl = [f"-{(n-1-i)*15}m" for i in tick_idx]
    tick_idx += [int(fut_x[1]), int(fut_x[2]), int(fut_x[4])]
    tick_lbl += ["+1h", "+2h", "+4h"]
    ax.set_xticks(tick_idx)
    ax.set_xticklabels(tick_lbl, fontsize=8, color="#cbd5e1")
    ax.tick_params(axis="y", labelsize=8.5, colors="#cbd5e1")

    setup_summary = (
        f"{setup['side']} @ {setup['entry']:,.2f} | SL* {setup['sl']:,.2f} | TP1/2 {setup['tp1']:,.2f}/{setup['tp2']:,.2f} | R:R 1:{setup['rr_net']:.2f}"
        if setup
        else "Đứng ngoài chờ đồng pha M15+H1 hoặc Sweep+MSB"
    )
    ax.set_title(
        f"ZEUS QUANT v6.0 • {session_title} — {now_vn} GMT+7 [{source_label}]\n"
        f"Pha: {smc['amd_phase']}  |  Chế độ: {qm['regime']}  |  Giá: {p0:,.2f}",
        fontsize=10.5,
        fontweight="bold",
        color="#f8fafc",
        loc="left",
        pad=10,
    )
    fig.text(
        0.015,
        0.015,
        f"Setup: {setup_summary}   •   VR(2)={qm['vr2']:.2f} | Hurst={qm['hurst']:.2f} | Wavelet ER={qm['wavelet_er']:.2f} | H1 ADX={qm['adx_h1']:.1f}",
        fontsize=8.2,
        color="#94a3b8",
        family="monospace",
    )
    ax.legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True, facecolor="#0f172a", edgecolor="#334155")
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
