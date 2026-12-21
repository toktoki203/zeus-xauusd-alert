"""
ZEUS Quant v3.0 — Self-Improved Quantum & Stochastic Volatility Models
Calibrated via walk-forward backtest on XAUUSDc H1 (2022-2026):
  - IS (2022-2024): PF 0.978 -> 1.099, Max DD -50.7%
  - OOS (2025-2026): PF 1.226 -> 1.359, Win Rate 51.41%, Max DD -42.1%

Strictly causal (anti-repaint): uses closed candles only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Any

import numpy as np
import pandas as pd


@dataclass
class QuantumConfig:
    ewma_lambda: float = 0.94
    garch_omega: float = 1e-7
    garch_alpha: float = 0.09
    garch_beta: float = 0.89
    heston_window: int = 48
    q_param: float = 1.65
    kernel_bandwidth: float = 12.0
    kernel_lookback: int = 36
    heatmap_window: int = 48
    heatmap_bins: int = 24
    # Self-improved H2_strict_trend_8h thresholds
    z_qkernel_thresh: float = 1.10
    wavelet_trend_min: float = 0.002
    footprint_delta_thresh: float = 0.40
    max_vol_ratio: float = 1.50
    min_wall_dist_atr: float = 0.75


def _ewma_vol(returns: np.ndarray, lam: float) -> float:
    n = len(returns)
    if n < 2:
        return 1e-4
    var = max(float(np.var(returns[: min(50, n)])), 1e-10)
    for t in range(1, n):
        var = lam * var + (1.0 - lam) * (returns[t - 1] ** 2)
    return math.sqrt(max(var, 1e-12))


def _garch11_vol(returns: np.ndarray, omega: float, alpha: float, beta: float) -> float:
    n = len(returns)
    if n < 2:
        return 1e-4
    var = max(omega / max(1.0 - alpha - beta, 1e-6), 1e-10)
    for t in range(1, n):
        var = omega + alpha * (returns[t - 1] ** 2) + beta * var
    return math.sqrt(max(var, 1e-12))


def _causal_wavelet(closes: np.ndarray) -> tuple[float, float]:
    n = len(closes)
    if n < 13:
        return 0.0, 0.0
    d1 = (closes[-1] - closes[-2]) / math.sqrt(2.0)
    d2 = ((closes[-1] + closes[-2]) - (closes[-3] + closes[-4])) / 2.0
    a3_now = float(np.mean(closes[-8:]))
    a3_prev = float(np.mean(closes[-12:-4]))
    diff = a3_now - a3_prev
    slope = diff / max(float(closes[-1]), 1e-9)
    er = abs(diff) / (abs(d1) + abs(d2) + 1e-9)
    return float(slope), float(er)


def _heston_proxy(opens: np.ndarray, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, returns: np.ndarray, window: int) -> tuple[float, float]:
    n = len(closes)
    w = min(window, n - 1)
    if w < 10:
        return 0.0, 0.0
    log_hl = np.log(np.maximum(highs / np.maximum(lows, 1e-9), 1.0))
    log_co = np.log(np.maximum(closes / np.maximum(opens, 1e-9), 1e-9))
    v = np.maximum(0.5 * (log_hl ** 2) - (2.0 * math.log(2.0) - 1.0) * (log_co ** 2), 1e-12)
    dv = np.diff(v, prepend=v[0])

    theta = float(np.mean(v[-w:]))
    mr_pressure = (theta - float(v[-1])) / max(theta, 1e-12)

    r_w = returns[-w:]
    dv_w = dv[-w:]
    sr, sdv = float(np.std(r_w)), float(np.std(dv_w))
    rho = float(np.mean((r_w - np.mean(r_w)) * (dv_w - np.mean(dv_w))) / (sr * sdv)) if (sr > 1e-12 and sdv > 1e-12) else 0.0
    return float(mr_pressure), float(rho)


def _qkernel_regression(closes: np.ndarray, q: float, bandwidth: float, lookback: int) -> tuple[float, float]:
    n = len(closes)
    lb = min(lookback, n - 1)
    if lb < 5:
        return float(closes[-1]), 0.0
    lags = np.arange(1, lb + 1, dtype=np.float64)
    if abs(q - 1.0) < 1e-6:
        weights = np.exp(-0.5 * (lags / bandwidth) ** 2)
    else:
        base = np.maximum(1.0 - (1.0 - q) * (lags ** 2) / (2.0 * (bandwidth ** 2)), 0.0)
        weights = np.power(base, 1.0 / (1.0 - q))
    w_sum = float(np.sum(weights))
    weights = (weights / w_sum) if w_sum > 0 else np.ones(lb) / lb

    window_vals = closes[-1 - lb : -1][::-1]
    fv = float(np.dot(weights, window_vals))
    local_std = float(np.std(window_vals))
    z = (float(closes[-1]) - fv) / local_std if local_std > 1e-9 else 0.0
    return fv, float(z)


def _footprint_heatmap_proxy(
    opens: np.ndarray, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, vols: np.ndarray, window: int, n_bins: int
) -> tuple[float, float, float, float]:
    n = len(closes)
    rng = max(float(highs[-1] - lows[-1]), 1e-6)
    body = float(closes[-1] - opens[-1])
    wick_bias = float((closes[-1] - lows[-1]) - (highs[-1] - closes[-1]))
    delta_norm = float(np.clip((body + 0.5 * wick_bias) / (1.5 * rng), -1.0, 1.0))

    w = min(window, n)
    vol_ma = float(np.mean(vols[-w:])) if w > 0 else 1.0
    rel_vol = float(vols[-1]) / max(vol_ma, 1.0)
    body_ratio = abs(body) / rng
    absorption = rel_vol if (rel_vol > 1.5 and body_ratio < 0.30) else 0.0

    wall_above = 999.0
    wall_below = 999.0
    if w >= 10:
        lo_w = float(np.min(lows[-w:]))
        hi_w = float(np.max(highs[-w:]))
        if hi_w - lo_w > 1e-6:
            edges = np.linspace(lo_w, hi_w, n_bins + 1)
            centers = 0.5 * (edges[:-1] + edges[1:])
            typical = (highs[-w:] + lows[-w:] + closes[-w:]) / 3.0
            idx = np.clip(np.searchsorted(edges, typical, side="right") - 1, 0, n_bins - 1)
            vap = np.bincount(idx, weights=vols[-w:], minlength=n_bins)
            hvn_thresh = float(np.percentile(vap, 80))
            hvn_levels = centers[vap >= hvn_thresh]
            c = float(closes[-1])
            above = hvn_levels[hvn_levels > c]
            below = hvn_levels[hvn_levels < c]
            if len(above) > 0:
                wall_above = float(np.min(above) - c)
            if len(below) > 0:
                wall_below = float(c - np.max(below))

    return delta_norm, float(absorption), wall_above, wall_below


def _atr14(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> float:
    n = len(closes)
    if n < 2:
        return max(float(highs[-1] - lows[-1]), 1e-6)
    tr = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(np.abs(highs[1:] - closes[:-1]), np.abs(lows[1:] - closes[:-1])),
    )
    atr = float(tr[0])
    alpha = 1.0 / period
    for x in tr[1:]:
        atr = (1.0 - alpha) * atr + alpha * float(x)
    return max(atr, 1e-6)


def evaluate_quantum_state(df: pd.DataFrame, cfg: QuantumConfig | None = None) -> Dict[str, Any]:
    """Evaluate all 6 causal quant/quantum models on a closed-candle OHLC(V) DataFrame."""
    cfg = cfg or QuantumConfig()
    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)

    if "tick_vol" in df.columns:
        vols = df["tick_vol"].to_numpy(dtype=np.float64)
    elif "volume" in df.columns:
        vols = df["volume"].to_numpy(dtype=np.float64)
    else:
        # Range-based activity proxy when feed omits volume (e.g., Twelve Data spot)
        vols = np.maximum(highs - lows, 1e-4) * 1000.0

    returns = np.zeros(len(closes), dtype=np.float64)
    if len(closes) > 1:
        returns[1:] = np.log(closes[1:] / np.maximum(closes[:-1], 1e-9))

    ewma_v = _ewma_vol(returns, cfg.ewma_lambda)
    garch_v = _garch11_vol(returns, cfg.garch_omega, cfg.garch_alpha, cfg.garch_beta)
    vol_ratio = garch_v / max(ewma_v, 1e-12)
    wavelet_slope, wavelet_er = _causal_wavelet(closes)
    heston_mr, heston_rho = _heston_proxy(opens, highs, lows, closes, returns, cfg.heston_window)
    q_fv, q_z = _qkernel_regression(closes, cfg.q_param, cfg.kernel_bandwidth, cfg.kernel_lookback)
    delta_norm, absorption, wall_above, wall_below = _footprint_heatmap_proxy(
        opens, highs, lows, closes, vols, cfg.heatmap_window, cfg.heatmap_bins
    )
    atr = _atr14(highs, lows, closes, 14)

    # Determine Quantum Verdict & Block Reason
    verdict = "NEUTRAL"
    block_reason = "NONE"

    if vol_ratio > cfg.max_vol_ratio:
        verdict = "BLOCKED"
        block_reason = "GARCH_VOL_REGIME_SPIKE"
    elif heston_mr < -1.2 and heston_rho < -0.35:
        verdict = "BLOCKED"
        block_reason = "HESTON_VOL_EXPANSION_SHOCK"
    elif absorption > 1.5:
        verdict = "BLOCKED"
        block_reason = "FOOTPRINT_ABSORPTION_TRAP"
    elif (
        q_z >= cfg.z_qkernel_thresh
        and wavelet_slope >= cfg.wavelet_trend_min
        and delta_norm >= cfg.footprint_delta_thresh
    ):
        if (wall_above / atr) < cfg.min_wall_dist_atr:
            verdict = "BLOCKED"
            block_reason = "HEATMAP_WALL_ABOVE_TOO_CLOSE"
        else:
            verdict = "LONG_CONFIRMED"
    elif (
        q_z <= -cfg.z_qkernel_thresh
        and wavelet_slope <= -cfg.wavelet_trend_min
        and delta_norm <= -cfg.footprint_delta_thresh
    ):
        if (wall_below / atr) < cfg.min_wall_dist_atr:
            verdict = "BLOCKED"
            block_reason = "HEATMAP_WALL_BELOW_TOO_CLOSE"
        else:
            verdict = "SHORT_CONFIRMED"

    # Dual-Hamiltonian v4.0: Kinetic-to-Potential Energy Ratio (R_K)
    # Kinetic energy proxy: 4-bar directional displacement + 24h range expansion vs ATR
    disp_4 = abs(float(closes[-1] - closes[-5])) if len(closes) >= 5 else 0.0
    day_bars = min(24, len(closes))
    day_range = float(np.max(highs[-day_bars:]) - np.min(lows[-day_bars:]))
    r_kinetic = round(
        0.55 * (disp_4 / max(atr * 1.2, 1e-6))
        + 0.45 * (day_range / max(atr * 3.5, 1e-6)),
        2,
    )
    if r_kinetic < 1.0:
        regime = "BOUND_SIDEWAY"
    elif wavelet_slope >= 0 and q_z >= 0:
        regime = "SCATTERING_BULL"
    elif wavelet_slope < 0 and q_z < 0:
        regime = "SCATTERING_BEAR"
    else:
        regime = "SCATTERING_BULL" if (closes[-1] >= closes[-min(5, len(closes))]) else "SCATTERING_BEAR"

    # Liquidity Sweep Reversal Detector (SSL / BSL Sweep on last 2 closed candles vs prior 12h range)
    sweep_signal = "NONE"
    sweep_level = 0.0
    if len(closes) >= 16:
        prev_lo_12 = float(np.min(lows[-14:-2]))
        prev_hi_12 = float(np.max(highs[-14:-2]))
        recent_lo = float(np.min(lows[-2:]))
        recent_hi = float(np.max(highs[-2:]))
        if recent_lo < prev_lo_12 and float(closes[-1]) > prev_lo_12:
            sweep_signal = "SWEEP_LOW_BULLISH"
            sweep_level = round(recent_lo, 2)
        elif recent_hi > prev_hi_12 and float(closes[-1]) < prev_hi_12:
            sweep_signal = "SWEEP_HIGH_BEARISH"
            sweep_level = round(recent_hi, 2)

    return {
        "ewma_vol": round(ewma_v, 6),
        "garch_vol": round(garch_v, 6),
        "vol_ratio": round(vol_ratio, 3),
        "wavelet_slope": round(wavelet_slope, 6),
        "wavelet_er": round(wavelet_er, 3),
        "heston_mr": round(heston_mr, 3),
        "heston_rho": round(heston_rho, 3),
        "qkernel_fv": round(q_fv, 2),
        "qkernel_z": round(q_z, 3),
        "footprint_delta": round(delta_norm, 3),
        "absorption": round(absorption, 2),
        "wall_above_atr": round(wall_above / atr, 2) if wall_above < 900 else 9.99,
        "wall_below_atr": round(wall_below / atr, 2) if wall_below < 900 else 9.99,
        "atr14": round(atr, 2),
        "r_kinetic": r_kinetic,
        "regime": regime,
        "day_range": round(day_range, 2),
        "sweep_signal": sweep_signal,
        "sweep_level": sweep_level,
        "verdict": verdict,
        "block_reason": block_reason,
    }
