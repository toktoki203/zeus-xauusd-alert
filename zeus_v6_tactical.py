"""
ZEUS Quant v6.0 — Tactical Optimizer, Chronological Trade Manager Bridge & Telegram Enhancer.

Bridges frozen v4.3 research diagnostics (zeus_quant_engine.py) with proven v6.0 Quantum-SMC Pro:
  - Causal SMC (Sweep -> MSB -> Reclaim, Order Block, FVG 50%, ICT AMD)
  - Causal Quantum Expansion (VR(2), Hurst, Wavelet Haar ER >= 0.35) to prevent WAIT starvation
  - Fixed Anti-Sweep WKB SL* + TP1 (40% -> BE+0.1R) + TP2 Swing Gate + Strong Bounce Exit
  - Honest venue attribution & <= 1000 char Telegram caption guard for sendPhoto compatibility
"""

from __future__ import annotations

import copy
import html
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from quantum_models import QuantumConfig, _ema_np, evaluate_quantum_state
from setup_tracker import (
    load_tracker_state,
    register_new_setups,
    save_tracker_state,
    update_symbol_setups_chrono,
)
from zeus_execution_math import score_paths

VN = ZoneInfo("Asia/Ho_Chi_Minh")


def _clean_json(val: Any) -> Any:
    if isinstance(val, dict):
        return {str(k): _clean_json(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_clean_json(v) for v in val]
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return f if math.isfinite(f) else None
    return val


def _calc_wkb_reject(risk: float, sigma_1h: float) -> float:
    from zeus_quant_engine import wkb_reject

    gamma = (risk / max(sigma_1h, 1e-6)) * 1.15
    return float(wkb_reject(gamma))


def _mc_m15_paths(p0: float, mu_1h: float, sigma_1h: float, horizon_bars: int = 16, n_paths: int = 4000) -> np.ndarray:
    """
    Generate causal 15-min log-price Student-t (df=4.5) jump-diffusion paths for barrier evaluation.
    Starts at paths[:, 0] = p0 and runs `horizon_bars` steps (default 16 = 4 hours).
    """
    rng = np.random.default_rng(42060)
    dt = 0.25
    df_t = 4.5
    t_scale = math.sqrt((df_t - 2.0) / df_t)
    s = max(sigma_1h, 1e-6) / max(p0, 1e-6)
    m = mu_1h / max(p0, 1e-6)
    xs = np.zeros((n_paths, horizon_bars + 1), dtype=np.float64)
    for k in range(1, horizon_bars + 1):
        jumps = rng.poisson(0.13 * dt / 24.0, size=n_paths)
        z = rng.standard_t(df_t, size=n_paths) * t_scale
        step = (m - 0.5 * s * s) * dt + s * math.sqrt(dt) * z + s * np.sqrt(jumps) * rng.standard_normal(n_paths)
        xs[:, k] = xs[:, k - 1] + step
    return p0 * np.exp(np.clip(xs, -5.0, 5.0))


def compute_v6_tactical(f: pd.DataFrame, d: Dict[str, Any], sym: str, t: datetime) -> Dict[str, Any]:
    """Compute causal v6.0 Quantum-SMC state and optimal entry/SL*/TP1/TP2 candidate."""
    from zeus_quant_engine import aggregate

    offset = int(d.get("session_anchor_utc", 0))
    h1 = aggregate(f, 1, offset)
    if len(h1) < 20:
        h1 = aggregate(f, 1, 0)
    if len(h1) < 12:
        return {"version": "6.0", "status": "INSUFFICIENT_H1", "verdict": "WAIT", "regime": "COMPRESSION"}

    qm = evaluate_quantum_state(h1, f, QuantumConfig())
    smc = qm["smc"]

    c_m15 = f["close"].to_numpy(dtype=np.float64)
    c_h1 = h1["close"].to_numpy(dtype=np.float64)
    ema10_15 = float(_ema_np(c_m15, 10)[-1])
    ema20_15 = float(_ema_np(c_m15, 20)[-1])
    ema10_h1 = float(_ema_np(c_h1, 10)[-1])

    p0 = float(d["price"])
    sigma_1h = max(float(d.get("sigma_1h") or qm["sig_1h"]), 0.25)
    atr15 = max(float(smc.get("atr15") or d.get("sigma_m15") or 1.0), 0.1)
    verdict = qm["verdict"]
    regime = qm["regime"]

    # Roundtrip fee benchmark: $0.60/oz on XAUUSD (0.01 lot = 1 oz); ~2.5 bps for index/BTC
    roundtrip_cost = 0.60 if sym == "XAUUSD" else max(0.00025 * p0, 0.5)
    min_risk = max(1.0, 0.0012 * p0) if sym != "XAUUSD" else max(1.0, 0.45 * atr15)

    out: Dict[str, Any] = {
        "version": "6.0",
        "regime": regime,
        "verdict": verdict,
        "block_reason": qm["block_reason"],
        "vr2": qm["vr2"],
        "hurst": qm["hurst"],
        "adx_h1": qm["adx_h1"],
        "wavelet_er": qm["wavelet_er"],
        "wavelet_slope": qm["wavelet_slope"],
        "vol_ratio": qm["vol_ratio"],
        "qkernel_fv": qm["qkernel_fv"],
        "qkernel_z": qm["qkernel_z"],
        "footprint_delta": qm["footprint_delta"],
        "amd_phase": smc["amd_phase"],
        "manip_dir": smc["manip_dir"],
        "manip_level": smc["manip_level"],
        "acc_lo": smc["acc_lo"],
        "acc_hi": smc["acc_hi"],
        "acc_eq": smc["acc_eq"],
        "pool_lo": smc["pool_lo"],
        "pool_hi": smc["pool_hi"],
        "fvg_bull": smc.get("fvg_bull"),
        "fvg_bear": smc.get("fvg_bear"),
        "ob_bull": smc.get("ob_bull"),
        "ob_bear": smc.get("ob_bear"),
        "sweep_msb": smc.get("sweep_msb"),
        "ema10_m15": round(ema10_15, 2),
        "ema20_m15": round(ema20_15, 2),
        "ema10_h1": round(ema10_h1, 2),
        "watch_buy_above": round(max(ema10_15, ema10_h1), 2),
        "watch_sell_below": round(min(ema10_15, ema10_h1), 2),
        "status": "BLOCKED" if verdict == "BLOCKED" else "WATCH",
        "setup": None,
        "setup_candidate": None,
    }

    if verdict not in ("LONG_CONFIRMED", "SHORT_CONFIRMED"):
        return _clean_json(out)

    sign = 1 if verdict == "LONG_CONFIRMED" else -1
    side = "BUY" if sign == 1 else "SELL"
    ema_mid = round(0.5 * (ema10_15 + ema20_15), 2)
    zone_tag = "EMA10-EMA20"
    entry_zone = [round(min(ema10_15, ema20_15), 2), round(max(ema10_15, ema20_15), 2)]

    if sign == 1:
        fvg, ob = smc.get("fvg_bull"), smc.get("ob_bull")
        if fvg and ema20_15 <= fvg["mid"] <= p0:
            entry, zone_tag, entry_zone = float(fvg["mid"]), "FVG 50%", [fvg["lo"], fvg["hi"]]
        elif ob and ema20_15 <= ob["mid"] <= p0:
            entry, zone_tag, entry_zone = float(ob["mid"]), "Order Block", [ob["lo"], ob["hi"]]
        else:
            entry = min(ema_mid, round(p0 - 0.15 * atr15, 2))
        sl_star = round(entry - max(1.10 * sigma_1h, 1.15 * atr15), 2)
        if smc.get("sweep_msb") and smc["sweep_msb"]["dir"] == 1:
            sl_star = round(min(smc["sweep_msb"]["wick"] - 0.25 * atr15, sl_star), 2)
        risk = max(entry - sl_star, min_risk)
        sl_star = round(entry - risk, 2)
        tp1 = round(entry + 1.25 * risk, 2)
        tp2 = round(entry + 2.35 * risk, 2)
    else:
        fvg, ob = smc.get("fvg_bear"), smc.get("ob_bear")
        if fvg and p0 <= fvg["mid"] <= ema20_15:
            entry, zone_tag, entry_zone = float(fvg["mid"]), "FVG 50%", [fvg["lo"], fvg["hi"]]
        elif ob and p0 <= ob["mid"] <= ema20_15:
            entry, zone_tag, entry_zone = float(ob["mid"]), "Order Block", [ob["lo"], ob["hi"]]
        else:
            entry = max(ema_mid, round(p0 + 0.15 * atr15, 2))
        sl_star = round(entry + max(1.10 * sigma_1h, 1.15 * atr15), 2)
        if smc.get("sweep_msb") and smc["sweep_msb"]["dir"] == -1:
            sl_star = round(max(smc["sweep_msb"]["wick"] + 0.25 * atr15, sl_star), 2)
        risk = max(sl_star - entry, min_risk)
        sl_star = round(entry + risk, 2)
        tp1 = round(entry - 1.25 * risk, 2)
        tp2 = round(entry - 2.35 * risk, 2)

    wkb_rej_pct = round(_calc_wkb_reject(risk, sigma_1h) * 100.0, 1)
    rr_net = round((abs(tp2 - entry) - roundtrip_cost) / (risk + roundtrip_cost), 2)
    conf_entry = round(p0 + sign * 0.15 * atr15, 2)

    # Align directional MC drift for causal barrier fill/EV audit via zeus_execution_math.score_paths
    drift_dir = sign * max(abs(float(d.get("mu_1h", 0.0))), 0.20 * sigma_1h)
    paths = _mc_m15_paths(p0, drift_dir, sigma_1h, horizon_bars=16, n_paths=4000)
    bar_stats = score_paths(paths, "LONG" if sign == 1 else "SHORT", entry, sl_star, tp2, roundtrip_cost, ttl_steps=8)

    gate_ok = bool(wkb_rej_pct >= 72.0 and rr_net >= 1.35)
    setup_obj = {
        "id": f"{sym}:{d.get('closed_at', t.isoformat())}:{side}",
        "symbol": sym,
        "label": f"{sym} {side} ({zone_tag})",
        "side": side,
        "regime": regime,
        "entry": round(entry, 2),
        "breakout_trigger": conf_entry,
        "entry_zone": entry_zone,
        "sl": sl_star,
        "orig_sl": sl_star,
        "tp1": tp1,
        "tp2": tp2,
        "risk": round(risk, 2),
        "rr_net": rr_net,
        "wkb_reject_pct": wkb_rej_pct,
        "zone_tag": zone_tag,
        "cost_usd": round(roundtrip_cost, 2),
        "mc_fill_pct": round(float(bar_stats["fill_pct"]), 1),
        "mc_p_tp_pct": round(float(bar_stats["p_tp_pct"]), 1) if bar_stats.get("p_tp_pct") is not None else None,
        "mc_ev_eff_r": round(float(bar_stats["ev_eff"]), 3),
        "mc_lcb_95_r": round(float(bar_stats["mc_lcb_95"]), 3) if bar_stats.get("mc_lcb_95") is not None else None,
        "invalidation": sl_star,
        "state": "PENDING",
        "tp1_hit": False,
        "tp2_hit": False,
        "locked_r": 0.0,
        "rem_weight": 1.0,
        "checks": 0,
        "opened_at": d.get("timestamp_vn") or t.astimezone(VN).strftime("%d/%m/%Y %H:%M"),
        "last_bar_iso": str(d.get("closed_at") or f.index[-1].isoformat()),
    }

    out["setup"] = setup_obj
    if gate_ok:
        out["status"] = f"SIGNAL_{side}"
        out["setup_candidate"] = setup_obj
    else:
        out["status"] = "FILTERED_WAIT"
    return _clean_json(out)


def attach_v6_plan(
    d: Dict[str, Any],
    f: pd.DataFrame,
    sym: str,
    t: datetime,
    *,
    data_dir: Path,
    offline: bool = False,
) -> None:
    """
    Compute & attach v6_plan, update persistent trade lifecycle state (when not offline),
    and store chronological lifecycle events on `d`.
    Preserves all frozen v4.3 top-level schema fields intact.
    """
    v6 = compute_v6_tactical(f, d, sym, t)
    d["v6_plan"] = v6
    events: List[Dict[str, Any]] = []
    active_for_sym: Optional[Dict[str, Any]] = None

    state_file = Path(data_dir) / "active_setups.json"
    daily_dir = Path(data_dir) / "daily"

    if not offline and d.get("data_mode") in ("ALTERNATE", "LIVE_API", "PROXY") and not d.get("stale"):
        tracker = load_tracker_state(state_file)
        sym_setups = list(tracker.get(sym, []))
        sym_setups, events = update_symbol_setups_chrono(sym_setups, f, daily_dir=daily_dir)

        cand = v6.get("setup_candidate")
        if cand is not None:
            before_ids = {x.get("id") for x in sym_setups}
            sym_setups = register_new_setups(sym_setups, [copy.deepcopy(cand)], max_active=1, replace_pending_opposite=True)
            for x in sym_setups:
                if x.get("id") == cand.get("id") and cand.get("id") not in before_ids:
                    events.append(
                        {
                            "event_id": f"{cand['id']}:NEW_SETUP",
                            "symbol": sym,
                            "kind": "NEW_SETUP",
                            "text": (
                                f"🎯 <b>NEW SETUP {sym} {cand['side']}</b> ({cand['zone_tag']}) • "
                                f"Entry <code>{cand['entry']:,.2f}</code> | SL* <code>{cand['sl']:,.2f}</code> | "
                                f"TP1 <code>{cand['tp1']:,.2f}</code> | TP2 <code>{cand['tp2']:,.2f}</code>"
                            ),
                        }
                    )
        tracker[sym] = sym_setups
        save_tracker_state(tracker, state_file)
        active_for_sym = sym_setups[0] if sym_setups else None

    d["v6_active"] = _clean_json(active_for_sym)
    d["v6_events"] = _clean_json(events)


def _format_v6_caption_block(sym: str, d: Dict[str, Any]) -> Optional[str]:
    """Concise HTML summary (<460 chars) for Telegram photo captions."""
    v6 = d.get("v6_plan")
    if not isinstance(v6, dict):
        return None
    active = d.get("v6_active") if isinstance(d.get("v6_active"), dict) else None
    lines: List[str] = []

    if active:
        st = active.get("state", "PENDING")
        side = active.get("side", "")
        tag = "SWING HOLD 🚀" if st == "SWING_HOLD" else ("TP1→BE 🎯" if active.get("tp1_hit") else st)
        lines.append(
            f"📌 Lệnh v6 [{tag}]: {side} @ {active['entry']:,.2f} | SL {active['sl']:,.2f} | "
            f"TP1 {active['tp1']:,.2f} | TP2 {active['tp2']:,.2f}"
        )

    status = v6.get("status")
    s = v6.get("setup")
    if status in ("SIGNAL_BUY", "SIGNAL_SELL") and isinstance(s, dict):
        icon = "🟢 BUY" if s["side"] == "BUY" else "🔴 SELL"
        lot_hint = "0.01 lot • Phí 0.6$" if sym == "XAUUSD" else f"WKB {s['wkb_reject_pct']:.0f}%"
        lines.append(f"⚡ <b>v6.0: {icon} ({html.escape(str(v6['regime']))})</b> [{lot_hint}]")
        lines.append(
            f"• Entry ({html.escape(str(s['zone_tag']))}): <code>{s['entry']:,.2f}</code> "
            f"(Breakout <code>{s['breakout_trigger']:,.2f}</code>)"
        )
        lines.append(f"• 🔒 SL* Anti-Sweep: <code>{s['sl']:,.2f}</code> (WKB {s['wkb_reject_pct']:.0f}%)")
        lines.append(
            f"• TP1 (40%→BE): <code>{s['tp1']:,.2f}</code> | TP2 (Swing): <code>{s['tp2']:,.2f}</code> (1:{s['rr_net']:.2f})"
        )
    elif status == "BLOCKED":
        lines.append(
            f"⛔ v6.0 BLOCKED ({html.escape(str(v6.get('block_reason', 'SHOCK')))}): "
            f"Pool {v6['pool_lo']:,.2f}–{v6['pool_hi']:,.2f}"
        )
    elif status in ("WATCH", "FILTERED_WAIT") and "watch_buy_above" in v6:
        lines.append(
            f"🔍 v6.0 ({html.escape(str(v6['regime']))}): "
            f"Canh BUY > {v6['watch_buy_above']:,.2f} | SELL < {v6['watch_sell_below']:,.2f}"
        )
    return "\n".join(lines) if lines else None


def _fit_telegram_caption(base_text: str, extra_block: str, *, active_signal: bool = False, max_len: int = 1000) -> str:
    """
    Replace boilerplate placeholder WAIT/no-order text when v6.0 tactical lines exist,
    keeping honest source caveats & length safely <= max_len (Telegram sendPhoto limit = 1024).
    """
    cleaned = base_text
    if active_signal:
        cleaned = cleaned.replace("WAIT / NGHIÊN CỨU", "v6.0 SETUP / NGHIÊN CỨU").replace(" / WAIT (", " / v6.0 SETUP (")
    for phrase in (
        "TRẠNG THÁI MÔ HÌNH: WAIT · Chưa có tín hiệu vào lệnh.",
        "Chưa có xác nhận lệnh; không đuổi giá.",
        "Chưa có tín hiệu vào lệnh.",
        "Đứng ngoài theo gate nghiên cứu.",
    ):
        cleaned = cleaned.replace(phrase, "")
    cleaned = "\n".join(line for line in cleaned.splitlines() if line.strip()).strip()
    candidate = f"{cleaned}\n\n{extra_block}"
    if len(candidate) <= max_len:
        return candidate
    budget = max_len - len(extra_block) - 5
    if budget > 80:
        trimmed = cleaned[:budget].rsplit("\n", 1)[0].strip()
        if trimmed:
            return f"{trimmed}\n...\n{extra_block}"[:max_len]
    return candidate[:max_len]


def enhance_notify_plan(
    snap: Dict[str, Any],
    previous: Dict[str, Any],
    now: datetime,
    output: List[Dict[str, Any]],
    reserve: Dict[str, Any],
    *,
    bootstrap: bool = False,
    allow_daily: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Safely upgrade Telegram notifications when `v6_plan` / `v6_events` are populated.
    If no asset contains `v6_plan` or `v6_events` (e.g., legacy test fixtures), returns (output, reserve) verbatim.
    """
    assets = snap.get("assets") if isinstance(snap, dict) else None
    if not isinstance(assets, dict) or not any(
        isinstance(d, dict) and ("v6_plan" in d or "v6_events" in d) for d in assets.values()
    ):
        return output, reserve

    new_output = [dict(item) for item in output]
    new_reserve = dict(reserve)
    now_iso = now.isoformat()
    covered_new_setup = set()

    # 1. Enrich scheduled DAILY_AMD / PRE_OPEN / IN_SESSION messages with v6.0 Setup & Active state
    for item in new_output:
        key = str(item.get("key", ""))
        cap = str(item.get("caption", ""))
        img = str(item.get("image") or "")
        matched_sym = next(
            (
                sym
                for sym in assets
                if key == sym
                or f":{sym}" in key
                or key.startswith(f"{sym}:")
                or f"snapshots/{sym}_" in img
                or f"· {sym} |" in cap
                or f" {sym} " in cap
            ),
            None,
        )
        if not matched_sym:
            continue
        d = assets[matched_sym]
        if d.get("stale") is True or d.get("data_mode") not in ("ALTERNATE", "LIVE_API", "PROXY"):
            continue
        block = _format_v6_caption_block(matched_sym, d)
        if block:
            is_sig = isinstance(d.get("v6_plan"), dict) and d["v6_plan"].get("status") in ("SIGNAL_BUY", "SIGNAL_SELL")
            item["caption"] = _fit_telegram_caption(cap, block, active_signal=bool(is_sig or d.get("v6_active")), max_len=1000)
            if is_sig:
                covered_new_setup.add(matched_sym)

    # 2. Dispatch actionable Setup Trigger & Lifecycle Trade Management Events (at-most-once via reserve)
    for sym, d in assets.items():
        if not isinstance(d, dict) or d.get("stale") is True:
            continue
        if d.get("data_mode") not in ("ALTERNATE", "LIVE_API", "PROXY"):
            continue
        events = d.get("v6_events") or []
        if not isinstance(events, list):
            continue
        img = d.get("snapshot_image")
        source_note = str(d.get("source") or sym)
        if sym == "XAUUSD" and "OANDA" not in source_note:
            source_note += " (không phải OANDA)"

        for ev in events:
            if not isinstance(ev, dict) or not ev.get("event_id"):
                continue
            rkey = f"V6:{ev['event_id']}"
            if rkey in previous or rkey in new_reserve:
                continue
            kind = str(ev.get("kind", ""))
            # Avoid duplicate notification if exact same message run already delivered Start-of-Day/Session card with same NEW_SETUP
            if kind == "NEW_SETUP" and sym in covered_new_setup:
                new_reserve[rkey] = now_iso
                continue

            v6 = d.get("v6_plan") or {}
            block = _format_v6_caption_block(sym, d) or ""
            header = f"🔔 <b>ZEUS v6.0 • {sym}</b> | {html.escape(source_note)}\n⏰ M15: {html.escape(str(d.get('timestamp_vn', '')))}"
            msg_parts = [header, str(ev.get("text", ""))]
            if kind == "NEW_SETUP" and block:
                msg_parts.append(block)
            elif isinstance(v6, dict) and v6.get("amd_phase"):
                msg_parts.append(f"• AMD: {html.escape(str(v6['amd_phase']))} | VR(2)={v6.get('vr2')} | ER={v6.get('wavelet_er')}")
            caption_txt = "\n\n".join(p for p in msg_parts if p)[:1000]

            use_img = img if (kind in ("NEW_SETUP", "FILLED", "SWING_HOLD", "STRONG_BOUNCE_EXIT") and img) else None
            new_reserve[rkey] = now_iso
            new_output.append(
                {
                    "key": rkey,
                    "caption": caption_txt,
                    "image": use_img,
                    "require_image": False,
                }
            )

    return new_output, new_reserve
