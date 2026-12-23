"""
ZEUS Quant v6.0 — Causal Econophysics + SMC Structural Engine
Combines:
  - EWMA(0.94), GARCH(1,1), Heston MR/rho, q-Kernel (q=1.65), Wavelet Haar ER & Slope
  - Variance Ratio VR(2), Hurst R/S, Parkinson Volatility, OHLC-binned Liquidity Density
  - Causal SMC: 24h BSL/SSL Pools, Sweep -> MSB -> Reclaim, Order Block (OB), FVG 50%
  - ICT AMD Phase Classification (Accumulation -> Manipulation -> Distribution)

Strictly causal (anti-repaint): uses closed candles only. Volume is never fabricated;
if feed volume is absent or NaN, structural profile uses uniform OHLC range bins only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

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
    # v6.0 calibrated thresholds
    vr2_min: float = 0.88
    hurst_min: float = 0.50
    adx_min: float = 20.0
    wavelet_er_min: float = 0.35
    wkb_min_reject: float = 0.72
    rr_min_net: float = 1.35


def _ema_np(arr: np.ndarray, period: int) -> np.ndarray:
    out = np.empty_like(arr, dtype=np.float64)
    out[0] = arr[0]
    k = 2.0 / (period + 1.0)
    for i in range(1, len(arr)):
        out[i] = k * arr[i] + (1.0 - k) * out[i - 1]
    return out


def _atr_series(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(closes)
    tr = np.empty(n, dtype=np.float64)
    tr[0] = max(float(highs[0] - lows[0]), 1e-6)
    if n > 1:
        tr[1:] = np.maximum(
            highs[1:] - lows[1:],
            np.maximum(np.abs(highs[1:] - closes[:-1]), np.abs(lows[1:] - closes[:-1])),
        )
    atr = np.empty(n, dtype=np.float64)
    atr[0] = tr[0]
    alpha = 1.0 / period
    for i in range(1, n):
        atr[i] = (1.0 - alpha) * atr[i - 1] + alpha * tr[i]
    return np.maximum(atr, 1e-6)


def _adx_val(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> float:
    n = len(closes)
    if n < period + 2:
        return 15.0
    up = np.diff(highs, prepend=highs[0])
    dn = -np.diff(lows, prepend=lows[0])
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    atr = _atr_series(highs, lows, closes, period)
    span = period * 2 - 1
    pdi = 100.0 * _ema_np(pdm, span) / atr
    mdi = 100.0 * _ema_np(mdm, span) / atr
    dx = 100.0 * np.abs(pdi - mdi) / np.maximum(pdi + mdi, 1e-9)
    return float(_ema_np(dx, span)[-1])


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


def _causal_wavelet_er(closes: np.ndarray) -> Tuple[float, float]:
    n = len(closes)
    if n < 16:
        return 0.0, 0.0
    a3_now = float(np.mean(closes[-8:]))
    a3_prev = float(np.mean(closes[-12:-4]))
    slope = (a3_now - a3_prev) / max(float(closes[-1]), 1e-9)
    net = abs(float(closes[-1] - closes[-11]))
    path = float(np.sum(np.abs(np.diff(closes[-11:]))))
    er = net / max(path, 1e-9)
    return float(slope), float(er)


def _variance_ratio_2(closes: np.ndarray, window: int = 24) -> float:
    sub = closes[-min(window, len(closes)) :]
    if len(sub) < 12:
        return 1.0
    r1 = np.diff(np.log(np.maximum(sub, 1e-9)))
    r2 = np.log(np.maximum(sub[2:], 1e-9) / np.maximum(sub[:-2], 1e-9))
    v1 = float(np.var(r1))
    v2 = float(np.var(r2))
    return 1.0 if v1 <= 1e-14 else v2 / (2.0 * v1)


def _hurst_rs(closes: np.ndarray, window: int = 32) -> float:
    sub = closes[-min(window, len(closes)) :]
    if len(sub) < 20:
        return 0.5
    r = np.diff(np.log(np.maximum(sub, 1e-9)))
    sd = float(np.std(r))
    if sd <= 1e-12:
        return 0.5
    dev = np.cumsum(r - np.mean(r))
    rng = float(np.max(dev) - np.min(dev))
    if rng <= 0:
        return 0.5
    return float(np.clip(math.log(rng / sd) / math.log(len(r)), 0.1, 0.9))


def _parkinson_sigma(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, window: int = 20) -> float:
    w = min(window, len(closes))
    if w < 1:
        return 1e-4
    hl = np.log(np.maximum(highs[-w:], 1e-9) / np.maximum(lows[-w:], 1e-9))
    var = float(np.mean(hl ** 2)) / (4.0 * math.log(2.0))
    return max(math.sqrt(max(var, 0.0)) * float(closes[-1]), 1e-6)


def _heston_proxy(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    returns: np.ndarray,
    window: int,
) -> Tuple[float, float]:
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
    rho = (
        float(np.mean((r_w - np.mean(r_w)) * (dv_w - np.mean(dv_w))) / (sr * sdv))
        if (sr > 1e-12 and sdv > 1e-12)
        else 0.0
    )
    return float(mr_pressure), float(rho)


def _qkernel_regression(closes: np.ndarray, q: float, bandwidth: float, lookback: int) -> Tuple[float, float]:
    n = len(closes)
    lb = min(lookback, n - 1)
    if lb < 5:
        return float(closes[-1]), 0.0
    lags = np.arange(1, lb + 1, dtype=np.float64)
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
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    vols: Optional[np.ndarray],
    window: int,
    n_bins: int,
) -> Tuple[float, float, float, float, bool]:
    rng = max(float(highs[-1] - lows[-1]), 1e-6)
    body = float(closes[-1] - opens[-1])
    wick_bias = float((closes[-1] - lows[-1]) - (highs[-1] - closes[-1]))
    delta_norm = float(np.clip((body + 0.5 * wick_bias) / (1.5 * rng), -1.0, 1.0))

    n = len(closes)
    w = min(window, n)
    have_vol = bool(
        vols is not None
        and len(vols) >= n
        and np.isfinite(vols[-w:]).all()
        and (vols[-w:] >= 0).all()
        and float(np.sum(vols[-w:])) > 0
    )

    absorption = 0.0
    if have_vol and w > 0:
        vol_ma = float(np.mean(vols[-w:]))
        rel_vol = float(vols[-1]) / max(vol_ma, 1e-9)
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
            weights_arr = vols[-w:] if have_vol else np.ones(w, dtype=np.float64)
            vap = np.bincount(idx, weights=weights_arr, minlength=n_bins)
            hvn_thresh = float(np.percentile(vap, 80))
            hvn_levels = centers[vap >= hvn_thresh]
            c = float(closes[-1])
            above = hvn_levels[hvn_levels > c]
            below = hvn_levels[hvn_levels < c]
            if len(above) > 0:
                wall_above = float(np.min(above) - c)
            if len(below) > 0:
                wall_below = float(c - np.max(below))
    return delta_norm, float(absorption), wall_above, wall_below, have_vol


def analyze_smc_structure(m15_df: pd.DataFrame, h1_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Strictly causal SMC analysis on closed M15 & H1 candles:
      - 24h BSL / SSL Liquidity Pools (prior closed H1 bars)
      - Causal k=2 M15 Swing Pivots
      - Liquidity Sweep -> Market Structure Break (MSB) within last 16 M15 bars
      - Fresh Bullish/Bearish FVG (3-candle imbalance) & Order Block (OB)
      - ICT AMD (Accumulation Box, Manipulation Sweep, Distribution DOL)
    """
    o15 = m15_df["open"].to_numpy(dtype=np.float64)
    h15 = m15_df["high"].to_numpy(dtype=np.float64)
    l15 = m15_df["low"].to_numpy(dtype=np.float64)
    c15 = m15_df["close"].to_numpy(dtype=np.float64)
    h_h1 = h1_df["high"].to_numpy(dtype=np.float64)
    l_h1 = h1_df["low"].to_numpy(dtype=np.float64)
    c_h1 = h1_df["close"].to_numpy(dtype=np.float64)

    n = len(c15)
    nh = len(c_h1)
    atr15_arr = _atr_series(h15, l15, c15, 14)
    a15 = float(atr15_arr[-1])

    # 24h Liquidity Pools (prior closed H1 bars strictly preceding the 4h manipulation window)
    anchor_h1 = max(1, nh - 4) if nh > 8 else max(1, nh - 1)
    start_h1 = max(0, anchor_h1 - 24)
    pool_hi = float(np.max(h_h1[start_h1:anchor_h1])) if nh > 2 else float(np.max(h_h1))
    pool_lo = float(np.min(l_h1[start_h1:anchor_h1])) if nh > 2 else float(np.min(l_h1))

    # Accumulation Box (recent consolidation window)
    acc_start = max(0, n - 36)
    acc_end = max(acc_start + min(8, n), n - 8) if n > 10 else max(1, n - 1)
    acc_hi = float(np.max(h15[acc_start:acc_end]))
    acc_lo = float(np.min(l15[acc_start:acc_end]))
    acc_eq = 0.5 * (acc_hi + acc_lo)

    # Causal M15 Swing Pivots (k=2; confirmation finished before last bar)
    sw_hi: List[Tuple[int, float]] = []
    sw_lo: List[Tuple[int, float]] = []
    for j in range(max(2, n - 40), max(2, n - 2)):
        if h15[j] >= h15[j - 2] and h15[j] >= h15[j - 1] and h15[j] > h15[j + 1] and h15[j] > h15[j + 2]:
            sw_hi.append((j, float(h15[j])))
        if l15[j] <= l15[j - 2] and l15[j] <= l15[j - 1] and l15[j] < l15[j + 1] and l15[j] < l15[j + 2]:
            sw_lo.append((j, float(l15[j])))

    # Liquidity Sweep -> MSB Detector in last 16 M15 bars
    sweep_msb: Optional[Dict[str, Any]] = None
    for s in range(max(4, n - 16), n):
        if l15[s] < pool_lo - 0.04 * a15 and c15[s] > pool_lo:
            msb_lvl = next((p for idx, p in reversed(sw_hi) if idx < s), None)
            if msb_lvl is not None:
                min_wick = float(np.min(l15[s:n]))
                broken = any(c15[k] > msb_lvl for k in range(s, n))
                if broken and l15[-1] >= min_wick:
                    sweep_msb = {
                        "dir": 1,
                        "wick": round(min_wick, 2),
                        "msb_level": round(msb_lvl, 2),
                        "pool": round(pool_lo, 2),
                        "bar_idx": s,
                    }
        if h15[s] > pool_hi + 0.04 * a15 and c15[s] < pool_hi:
            msb_lvl = next((p for idx, p in reversed(sw_lo) if idx < s), None)
            if msb_lvl is not None:
                max_wick = float(np.max(h15[s:n]))
                broken = any(c15[k] < msb_lvl for k in range(s, n))
                if broken and h15[-1] <= max_wick:
                    sweep_msb = {
                        "dir": -1,
                        "wick": round(max_wick, 2),
                        "msb_level": round(msb_lvl, 2),
                        "pool": round(pool_hi, 2),
                        "bar_idx": s,
                    }

    # Fresh 3-candle FVG & Order Block (scan last few bars so FVG stays visible during pullback)
    fvg_bull = None
    fvg_bear = None
    for idx in range(n - 1, max(2, n - 8), -1):
        if fvg_bull is None and l15[idx] > h15[idx - 2] + 0.04 * a15 and c15[-1] >= h15[idx - 2]:
            fvg_bull = {
                "lo": round(float(h15[idx - 2]), 2),
                "hi": round(float(l15[idx]), 2),
                "mid": round(0.5 * (float(h15[idx - 2]) + float(l15[idx])), 2),
            }
        if fvg_bear is None and h15[idx] < l15[idx - 2] - 0.04 * a15 and c15[-1] <= l15[idx - 2]:
            fvg_bear = {
                "lo": round(float(h15[idx]), 2),
                "hi": round(float(l15[idx - 2]), 2),
                "mid": round(0.5 * (float(h15[idx]) + float(l15[idx - 2])), 2),
            }

    ob_bull = None
    ob_bear = None
    for m in range(n - 2, max(0, n - 10), -1):
        if ob_bull is None and c15[m] < o15[m]:
            ob_bull = {
                "lo": round(float(l15[m]), 2),
                "hi": round(float(h15[m]), 2),
                "mid": round(0.5 * (float(l15[m]) + float(h15[m])), 2),
            }
        if ob_bear is None and c15[m] > o15[m]:
            ob_bear = {
                "lo": round(float(l15[m]), 2),
                "hi": round(float(h15[m]), 2),
                "mid": round(0.5 * (float(l15[m]) + float(h15[m])), 2),
            }

    # ICT AMD Phase Classification
    p_now = float(c15[-1])
    recent_lo = float(np.min(l15[-min(12, n) :]))
    recent_hi = float(np.max(h15[-min(12, n) :]))
    if sweep_msb is not None:
        amd_phase = "DISTRIBUTION (Sau Sweep+MSB)"
        manip_dir = "Judas Quét Đáy → Kéo Tăng" if sweep_msb["dir"] == 1 else "Judas Quét Đỉnh → Xả Giảm"
        manip_level = sweep_msb["wick"]
    elif recent_lo < acc_lo - 0.15 * a15 and p_now > acc_lo:
        amd_phase = "MANIPULATION (SSL Judas Sweep)"
        manip_dir = "Quét đáy hộp A → Canh Bullish MSB"
        manip_level = round(recent_lo, 2)
    elif recent_hi > acc_hi + 0.15 * a15 and p_now < acc_hi:
        amd_phase = "MANIPULATION (BSL Judas Sweep)"
        manip_dir = "Quét đỉnh hộp A → Canh Bearish MSB"
        manip_level = round(recent_hi, 2)
    elif p_now > acc_hi or p_now < acc_lo:
        amd_phase = "DISTRIBUTION (Mở rộng xu hướng)"
        manip_dir = "Phá hộp A hướng lên" if p_now > acc_hi else "Phá hộp A hướng xuống"
        manip_level = round(acc_hi if p_now > acc_hi else acc_lo, 2)
    else:
        amd_phase = "ACCUMULATION (Tích lũy trong hộp)"
        manip_dir = "Chờ Judas Sweep 2 đầu hộp"
        manip_level = round(acc_eq, 2)

    return {
        "atr15": round(a15, 2),
        "pool_hi": round(pool_hi, 2),
        "pool_lo": round(pool_lo, 2),
        "acc_hi": round(acc_hi, 2),
        "acc_lo": round(acc_lo, 2),
        "acc_eq": round(acc_eq, 2),
        "acc_start_idx": acc_start,
        "acc_end_idx": acc_end,
        "last_sw_hi": round(sw_hi[-1][1], 2) if sw_hi else round(pool_hi, 2),
        "last_sw_lo": round(sw_lo[-1][1], 2) if sw_lo else round(pool_lo, 2),
        "sweep_msb": sweep_msb,
        "fvg_bull": fvg_bull,
        "fvg_bear": fvg_bear,
        "ob_bull": ob_bull,
        "ob_bear": ob_bear,
        "amd_phase": amd_phase,
        "manip_dir": manip_dir,
        "manip_level": manip_level,
    }


def evaluate_quantum_state(
    h1_df: pd.DataFrame, m15_df: Optional[pd.DataFrame] = None, cfg: Optional[QuantumConfig] = None
) -> Dict[str, Any]:
    """Evaluate v6.0 Quantum Econophysics + SMC state strictly on CLOSED candles."""
    cfg = cfg or QuantumConfig()
    opens = h1_df["open"].to_numpy(dtype=np.float64)
    highs = h1_df["high"].to_numpy(dtype=np.float64)
    lows = h1_df["low"].to_numpy(dtype=np.float64)
    closes = h1_df["close"].to_numpy(dtype=np.float64)

    vols: Optional[np.ndarray] = None
    if "tick_vol" in h1_df.columns:
        vols = pd.to_numeric(h1_df["tick_vol"], errors="coerce").to_numpy(dtype=np.float64)
    elif "volume" in h1_df.columns:
        vols = pd.to_numeric(h1_df["volume"], errors="coerce").to_numpy(dtype=np.float64)

    returns = np.zeros(len(closes), dtype=np.float64)
    if len(closes) > 1:
        returns[1:] = np.log(np.maximum(closes[1:], 1e-9) / np.maximum(closes[:-1], 1e-9))

    ewma_v = _ewma_vol(returns, cfg.ewma_lambda)
    garch_v = _garch11_vol(returns, cfg.garch_omega, cfg.garch_alpha, cfg.garch_beta)
    vol_ratio = garch_v / max(ewma_v, 1e-12)
    heston_mr, heston_rho = _heston_proxy(opens, highs, lows, closes, returns, cfg.heston_window)
    q_fv, q_z = _qkernel_regression(closes, cfg.q_param, cfg.kernel_bandwidth, cfg.kernel_lookback)
    delta_norm, absorption, wall_above, wall_below, vol_avail = _footprint_heatmap_proxy(
        opens, highs, lows, closes, vols, cfg.heatmap_window, cfg.heatmap_bins
    )
    atr_h1 = float(_atr_series(highs, lows, closes, 14)[-1])
    vr2 = _variance_ratio_2(closes, 24)
    hurst = _hurst_rs(closes, 32)
    adx_h1 = _adx_val(highs, lows, closes, 14)

    ref_df = m15_df if m15_df is not None else h1_df
    c_ref = ref_df["close"].to_numpy(dtype=np.float64)
    h_ref = ref_df["high"].to_numpy(dtype=np.float64)
    l_ref = ref_df["low"].to_numpy(dtype=np.float64)
    w_slope, w_er = _causal_wavelet_er(c_ref)
    sig_m15 = _parkinson_sigma(h_ref, l_ref, c_ref, 20)
    sig_1h = sig_m15 * 2.0
    flash_shock = len(c_ref) >= 2 and abs(float(c_ref[-1] - c_ref[-2])) >= 3.2 * sig_m15

    smc = analyze_smc_structure(ref_df, h1_df)

    h1_last = float(closes[-1])
    wall_break = h1_last > smc["pool_hi"] or h1_last < smc["pool_lo"]
    scatter = wall_break or (vr2 >= cfg.vr2_min and adx_h1 >= cfg.adx_min and hurst >= cfg.hurst_min)

    ema10_15 = _ema_np(c_ref, 10)
    ema20_15 = _ema_np(c_ref, 20)
    ema10_h1 = _ema_np(closes, 10)

    bull_m15 = bool(c_ref[-1] > ema10_15[-1] and ema10_15[-1] > ema20_15[-1])
    bear_m15 = bool(c_ref[-1] < ema10_15[-1] and ema10_15[-1] < ema20_15[-1])
    bull_h1 = h1_last > float(ema10_h1[-1])
    bear_h1 = h1_last < float(ema10_h1[-1])

    regime = "COMPRESSION"
    verdict = "WAIT"
    block_reason = "NONE"

    if flash_shock:
        regime = "VOLATILITY_SHOCK"
        verdict = "BLOCKED"
        block_reason = "FLASH_SHOCK_3.2_SIGMA"
    elif vol_ratio > 2.20:
        regime = "VOLATILITY_SHOCK"
        verdict = "BLOCKED"
        block_reason = "GARCH_SPIKE"
    elif smc["sweep_msb"] is not None:
        d = smc["sweep_msb"]["dir"]
        if d == 1 and bull_m15 and bull_h1:
            regime = "SWEEP_MSB_RECLAIM"
            verdict = "LONG_CONFIRMED"
        elif d == -1 and bear_m15 and bear_h1:
            regime = "SWEEP_MSB_RECLAIM"
            verdict = "SHORT_CONFIRMED"
    if verdict == "WAIT" and not flash_shock:
        allow_exp = scatter or (
            w_er >= cfg.wavelet_er_min
            and ((w_slope > 0 and bull_m15 and bull_h1) or (w_slope < 0 and bear_m15 and bear_h1))
        )
        if allow_exp and bull_m15 and bull_h1:
            regime = "QUANTUM_EXPANSION"
            verdict = "LONG_CONFIRMED"
        elif allow_exp and bear_m15 and bear_h1:
            regime = "QUANTUM_EXPANSION"
            verdict = "SHORT_CONFIRMED"
        elif scatter:
            regime = "SCATTER_PULLBACK_WAIT"

    day_bars = min(24, len(closes))
    day_range = float(np.max(highs[-day_bars:]) - np.min(lows[-day_bars:]))

    return {
        "ewma_vol": round(ewma_v, 6),
        "garch_vol": round(garch_v, 6),
        "vol_ratio": round(vol_ratio, 3),
        "wavelet_slope": round(w_slope, 6),
        "wavelet_er": round(w_er, 3),
        "vr2": round(vr2, 3),
        "hurst": round(hurst, 3),
        "adx_h1": round(adx_h1, 2),
        "heston_mr": round(heston_mr, 3),
        "heston_rho": round(heston_rho, 3),
        "qkernel_fv": round(q_fv, 2),
        "qkernel_z": round(q_z, 3),
        "footprint_delta": round(delta_norm, 3),
        "absorption": round(absorption, 2),
        "volume_available": vol_avail,
        "wall_above_atr": round(wall_above / atr_h1, 2) if wall_above < 900 else 9.99,
        "wall_below_atr": round(wall_below / atr_h1, 2) if wall_below < 900 else 9.99,
        "atr14": round(atr_h1, 2),
        "atr15": smc["atr15"],
        "sig_m15": round(sig_m15, 2),
        "sig_1h": round(sig_1h, 2),
        "day_range": round(day_range, 2),
        "regime": regime,
        "verdict": verdict,
        "block_reason": block_reason,
        "smc": smc,
    }
