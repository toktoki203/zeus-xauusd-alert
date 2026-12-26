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
import re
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
        return {"version": "6.1", "status": "INSUFFICIENT_H1", "verdict": "WAIT", "regime": "COMPRESSION"}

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
        "version": "6.1",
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
    drift_dir = float(d.get("mu_1h", 0.0)) if sym == "BTCUSD" else sign * max(abs(float(d.get("mu_1h", 0.0))), 0.20 * sigma_1h)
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
    from zeus_bybit import SOURCE as BYBIT_SOURCE, INSTRUMENT as BYBIT_INSTRUMENT
    exact_crypto=sym=="BTCUSD" and d.get("source")==BYBIT_SOURCE and d.get("data_mode")=="LIVE_API"
    early=d.get("early_reversal") if exact_crypto else None
    if exact_crypto:
        stages=[(early or {}).get(tf,{}) for tf in ("M15","M30")]
        candidate=v6.get("setup_candidate")
        if candidate:
            if not all(x.get("status") for x in stages) or any(x.get("status")=="NO_VOLUME_OR_WARMUP" for x in stages):
                v6.update(status="FILTERED_WAIT",setup=None,setup_candidate=None,block_reason="BYBIT_VOLUME_UNAVAILABLE")
            elif candidate["side"]=="BUY" and any(x.get("veto_long") for x in stages):
                v6.update(status="FILTERED_WAIT",setup=None,setup_candidate=None,block_reason="EARLY_TRAP_VETO_LONG")
            elif candidate["side"]=="SELL" and any(x.get("veto_long") or x.get("status")=="PUMP_FAIL" for x in stages) and not any(x.get("status")=="MSS_FVG_CONFIRMED" for x in stages):
                v6.update(status="FILTERED_WAIT",setup=None,setup_candidate=None,block_reason="WAIT_MSS_FVG")
            elif (candidate.get("mc_ev_eff_r", -1) < 0.10 or (candidate.get("mc_lcb_95_r") or 0) <= 0 or candidate["rr_net"] < 2.0 or candidate["cost_usd"] / max(candidate["risk"], 1e-9) > 0.15):
                v6.update(status="FILTERED_WAIT",setup=None,setup_candidate=None,block_reason="BTC_RESEARCH_COST_EV_GATE")
            else:
                candidate["source_basis"]=BYBIT_INSTRUMENT
                candidate["id"]+=":BYBIT"
        v6["early_reversal"]={tf:x.get("status") for tf,x in zip(("M15","M30"),stages)}
    d["v6_plan"] = v6
    events: List[Dict[str, Any]] = []
    active_for_sym: Optional[Dict[str, Any]] = None

    state_file = Path(data_dir) / "active_setups.json"
    daily_dir = Path(data_dir) / "daily"

    if not offline and d.get("data_mode") in ("ALTERNATE", "LIVE_API", "PROXY") and not d.get("stale") and (sym!="BTCUSD" or exact_crypto):
        tracker = load_tracker_state(state_file)
        sym_setups = list(tracker.get(sym, []))
        if exact_crypto:
            # Never replay old OKX/spot/unknown setups on a different Bybit price series.
            legacy=[x for x in sym_setups if x.get("source_basis")!=BYBIT_INSTRUMENT]
            if legacy:
                tracker.setdefault("BTCUSD_LEGACY_FEED",[]).extend(legacy)
                d["legacy_crypto_paused"]=len(tracker["BTCUSD_LEGACY_FEED"])
            sym_setups=[x for x in sym_setups if x.get("source_basis")==BYBIT_INSTRUMENT]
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

    if exact_crypto and not offline and not d.get("stale") and isinstance(early,dict):
        # Half-hourly transport may see two closed M15 bars; emit only recent transitions once.
        for tf in ("M15","M30"):
            for ev in early.get(tf,{}).get("events",[]):
                kind=ev.get("kind")
                if kind not in ("PUMP_WATCH","EXHAUSTION","ARMED_SELL_WATCH","PUMP_FAIL","MSS_FVG_CONFIRMED","INVALID"):continue
                age=(pd.Timestamp(t)-pd.Timestamp(ev["closed_at"])).total_seconds()
                if not 0<=age<=35*60:continue
                label={"PUMP_WATCH":"🟡 PUMP? · CẢNH BÁO","EXHAUSTION":"⚠️ EXHAUSTION · ĐUỐI LỰC","ARMED_SELL_WATCH":"🟠 ARMED SELL · CHỜ MSS",
                       "PUMP_FAIL":"🔴 PUMP FAIL · PHÁ BIÊN","MSS_FVG_CONFIRMED":"🔴 MSS + FVG · CHỜ RETEST","INVALID":"⚪ TRAP INVALID"}[kind]
                oi=ev.get("oi") or {}
                detail=f"RVOL {_px(ev.get('rvol'))}x · VDR {_px(ev.get('vdr'))} · RSI {_px(ev.get('rsi'))}"
                if ev.get("top") is not None:detail+=f"\nZone {_px(ev.get('bottom'))}–{_px(ev.get('top'))}"
                if ev.get("fvg_high") is not None:detail+=f"\nFVG {_px(ev.get('fvg_low'))}–{_px(ev.get('fvg_high'))}"
                if ev.get("pattern"):detail+=" · "+str(ev["pattern"])
                if oi.get("status")=="OI_OBSERVED":
                    detail+=f"\nOI Bybit: {_px(oi.get('value'))} BTC · Δ {_px(oi.get('oi_elapsed_minutes'))}m {_px(oi.get('delta_pct'))}% · {str(oi.get('as_of'))[:16]} UTC (context; first-seen unverified)"
                else: detail+="\nOI Bybit: chưa đủ dữ liệu"
                events.append(dict(event_id=f"BYBIT:{tf}:{ev['closed_at']}:{kind}",symbol=sym,kind="EARLY_REVERSAL",
                    tf=tf,closed_at=ev["closed_at"],text=label+"\n"+detail+"\nWATCH nghiên cứu; không phải lệnh, không chứng minh volume giả."))

    d["v6_active"] = _clean_json(active_for_sym)
    d["v6_events"] = _clean_json(events)


def telegram_plain(text: Any) -> str:
    """Renderer and transport use plain text consistently; no raw HTML or entity leaks."""
    return html.unescape(re.sub(r"</?(?:b|code|i|strong|em)>", "", str(text), flags=re.I))


def _px(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return f"{value:,.2f}"
    return "—"


def _source(sym: str, d: Dict[str, Any]) -> str:
    source = str(d.get("source") or sym)
    if sym == "XAUUSD" and "OANDA" not in source:
        source += " (không phải OANDA)"
    return telegram_plain(source)


def _setup_block(setup: Dict[str, Any], *, tracked: bool, gate: str) -> str:
    """One ticket, always explicitly labelled research; tracked state wins over new candidates."""
    state = str(setup.get("state", "PENDING"))
    side = str(setup.get("side", "—"))
    title = {"PENDING": "CHỜ GIÁ VỀ ENTRY", "ACTIVE": "ĐÃ CHẠM ENTRY", "SWING_HOLD": "THEO DÕI SWING"}.get(state, state)
    if not tracked:
        title = "ỨNG VIÊN · CHƯA THEO DÕI"
    elif state == "ACTIVE" and setup.get("tp1_hit"):
        title = "ĐÃ CHẠM TP1 · THEO DÕI"
    icon = "🟢" if side == "BUY" else "🔴" if side == "SELL" else "⚪"
    lines = [f"{icon} {side} · {title} (mô phỏng) · THỰC THI {gate}",
        f"Mã: {telegram_plain(setup.get('id','—'))}",
        f"📍 Entry: {_px(setup.get('entry'))} · {telegram_plain(setup.get('zone_tag','—'))}",
        f"🛑 SL*: {_px(setup.get('sl'))}",
        f"🎯 TP1: {_px(setup.get('tp1'))} (40%)",
        f"🏁 TP2: {_px(setup.get('tp2'))} (swing/chốt)",
        f"📐 R:R ròng tới TP2: 1:{_px(setup.get('rr_net'))}"]
    ev = setup.get("mc_ev_eff_r")
    if isinstance(ev, (int,float)) and math.isfinite(ev):
        lines.append(f"MC EV {ev:+.3f}R · mô phỏng, chưa hiệu chuẩn OOS")
    wkb = setup.get("wkb_reject_pct")
    if isinstance(wkb, (int,float)) and math.isfinite(wkb):
        lines.append(f"WKB {wkb:.0f}% · heuristic, không phải xác suất tránh SL")
    if state=="PENDING":
        lines.append("Chờ hồi; hết hạn theo tracker, không Buy/Sell đuổi.")
    lines.append(f"Gate thực thi: {gate} · không xác nhận khớp broker.")
    return "\n".join(lines)


def _format_v6_caption_block(sym: str, d: Dict[str, Any]) -> Optional[str]:
    v6 = d.get("v6_plan")
    if not isinstance(v6, dict):
        return None
    active = d.get("v6_active") if isinstance(d.get("v6_active"), dict) else None
    gate = str(d.get("action_gate","WAIT"))
    if active:
        return _setup_block(active,tracked=True,gate=gate)
    status = v6.get("status")
    setup = v6.get("setup")
    if status in ("SIGNAL_BUY","SIGNAL_SELL") and isinstance(setup,dict):
        return _setup_block(setup,tracked=False,gate=gate)
    ver=str(v6.get("version") or "6.0")
    if status in ("WAIT_NO_FEED","INSUFFICIENT_H1"):
        return f"⏸️ v{ver} WAIT · không có dữ liệu xác minh"
    if status == "BLOCKED":
        return f"⛔ v{ver} WAIT · {telegram_plain(v6.get('block_reason','SHOCK'))}\nRange: {_px(v6.get('pool_lo'))}–{_px(v6.get('pool_hi'))}"
    if status in ("WATCH","FILTERED_WAIT"):
        return (f"⏸️ v{ver} WAIT · {telegram_plain(v6.get('block_reason') or v6.get('regime','—'))}\n"
                f"Quan sát đóng M15: trên {_px(v6.get('watch_buy_above'))} / dưới {_px(v6.get('watch_sell_below'))}")
    return None


def _fit_telegram_caption(base_text: str, extra_block: str, *, active_signal: bool=False, max_len: int=1000, version: str="6.0", snapshot_tf: str="M15") -> str:
    """Prioritize the single ticket; preserve session header and important observation levels."""
    lines=telegram_plain(base_text).splitlines()
    title=lines[0] if lines else f"ZEUS v{version}"
    # Keep the actual execution gate, never replace WAIT with a tactical candidate.
    context=[x for x in lines[1:] if x.startswith(("Nguồn:","Giá:","Giá ","PDH / PDL","Daily Open","Hộp Á","Bias ")) or "Nguồn " in x][:5]
    title=title.replace("v4.3+",f"v{version} / v4.3+")
    head=f"{title}\nKhung setup: M15 · snapshot {snapshot_tf} · bối cảnh H1" if snapshot_tf!="M15" else f"{title}\nKhung setup & snapshot: M15 · bối cảnh H1"
    if active_signal:
        head+=f"\nv{version} SETUP = nghiên cứu, không phải PASS thực thi"
    core=f"{head}\n\n{extra_block}"
    for line in context:
        if len(core)+len(line)+1<=max_len:
            core+="\n"+line
    return core[:max_len]


def _event_text(ev: Dict[str, Any]) -> str:
    text=telegram_plain(ev.get("text",""))
    # Existing tracker states reflect the research feed, not a broker order.
    for old,new in (("ĐÃ KHỚP","GIÁ CHẠM ENTRY (mô phỏng)"),("HỦY LỆNH","HỦY SETUP"),
                    ("CẮT LỆNH NGAY (BOUNCE ĐẢO CHIỀU CỰC MẠNH)","CẢNH BÁO ĐẢO CHIỀU"),
                    ("Đóng tại","Mô phỏng thoát tại"),("CHỐT TOÀN BỘ","MÔ PHỎNG CHỐT TOÀN BỘ"),
                    ("Chốt 40%","Mô phỏng chốt 40%"),("dời SL về","SL mô phỏng về"),
                    ("Chốt thêm 30%","Mô phỏng chốt thêm 30%")):
        text=text.replace(old,new)
    return text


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
            item["caption"] = _fit_telegram_caption(cap, block, active_signal=bool(is_sig or d.get("v6_active")), max_len=1000, version=str((d.get("v6_plan") or {}).get("version") or "6.0"), snapshot_tf=str(d.get("snapshot_timeframe") or "M15"))
            if is_sig:
                shown=d.get("v6_active") or (d.get("v6_plan") or {}).get("setup")
                if isinstance(shown,dict) and shown.get("id"):
                    covered_new_setup.add(f"{shown['id']}:NEW_SETUP")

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
            if kind == "NEW_SETUP" and ev.get("event_id") in covered_new_setup:
                new_reserve[rkey] = now_iso
                continue

            v6 = d.get("v6_plan") or {}
            version=str(v6.get("version") or "6.0")
            tf=str(ev.get("tf") or "M15")
            stamp=pd.Timestamp(ev["closed_at"]).tz_convert(VN).strftime("%d/%m/%Y %H:%M") if ev.get("closed_at") else d.get("timestamp_vn","—")
            shown_sym="BTCUSDT.P" if sym=="BTCUSD" and d.get("source","").startswith("Bybit") else sym
            header = (f"🔔 ZEUS v{version} · {shown_sym} | {tf}\n"
                      f"⏰ Nến đóng: {stamp} GMT+7\n"
                      f"Nguồn: {_source(sym,d)}")
            if kind == "NEW_SETUP":
                # Match event id to the precise shown setup, not a subsequent candidate.
                candidates=(d.get("v6_active"),v6.get("setup"),v6.get("setup_candidate"))
                exact=next((x for x in candidates if isinstance(x,dict) and
                            f"{x.get('id')}:NEW_SETUP"==ev.get("event_id")),None)
                body=_setup_block(exact,tracked=exact is d.get("v6_active"),gate=str(d.get("action_gate","WAIT"))) if exact else (
                    _event_text(ev)+"\nỨng viên mô phỏng · không xác nhận khớp broker.")
            elif kind=="EARLY_REVERSAL":
                body=_event_text(ev)+"\nSnapshot M30 · gate thực thi WAIT."
            else:
                body=_event_text(ev)+"\nMô phỏng theo nguồn giá; không phải lệnh broker."
            caption_txt=f"{header}\n\n{body}"[:1000]

            use_img = img if (kind in ("NEW_SETUP", "FILLED", "SWING_HOLD", "STRONG_BOUNCE_EXIT", "EARLY_REVERSAL") and img) else None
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
