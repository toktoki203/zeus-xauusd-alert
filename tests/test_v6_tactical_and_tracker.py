import json
import struct
import tempfile
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from daily_summary_bot import export_daily_csv, format_dashboard_message, load_tracked_day_trades
from quantum_models import evaluate_quantum_state
from setup_tracker import register_new_setups, update_symbol_setups_chrono
from zeus_amd_forward import render_forward
import zeus_amd_forward as af
from zeus_notify import make_plan
import zeus_quant_engine as z
from zeus_v6_tactical import attach_v6_plan, compute_v6_tactical


def _trend_bars(n: int = 360, slope: float = 0.65, noise: float = 0.35, end_utc: str = "2026-12-23T08:00:00Z") -> pd.DataFrame:
    end = pd.Timestamp(end_utc)
    ix = pd.date_range(end=end, periods=n, freq="15min")
    rng = np.random.default_rng(17)
    base = 3600.0 + slope * np.arange(n) + rng.normal(0.0, noise, size=n)
    o = np.r_[base[0] - slope, base[:-1]]
    h = np.maximum(o, base) + max(0.55, noise * 0.9)
    l = np.minimum(o, base) - max(0.55, noise * 0.9)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": base}, index=ix)


def test_quantum_expansion_reduces_wait_and_handles_nan_volume():
    f = _trend_bars(360, slope=0.70)
    f["volume"] = np.nan
    h1 = z.aggregate(f, 1, 0)
    qm = evaluate_quantum_state(h1, f)
    assert qm["volume_available"] is False
    assert qm["verdict"] == "LONG_CONFIRMED"
    assert qm["regime"] in ("QUANTUM_EXPANSION", "SWEEP_MSB_RECLAIM")
    assert qm["wavelet_er"] >= 0.35
    json.dumps(qm, allow_nan=False)


def test_sweep_msb_reclaim_bullish_and_flash_shock_block():
    rng = np.random.default_rng(77)
    n = 320
    ix = pd.date_range(end="2026-12-23T08:00:00Z", periods=n, freq="15min")
    base = 3620.0 + np.cumsum(rng.normal(0.0, 1.4, size=n))
    o = np.r_[3620.0, base[:-1]]
    h = np.maximum(o, base) + 1.8
    l = np.minimum(o, base) - 1.8
    c = base.copy()
    # Stabilize prior H1 24h floor at 3608, then forge clean sweep below floor and bullish MSB reclaim
    l[-200:-16] = np.maximum(l[-200:-16], 3608.0)
    c[-200:-16] = np.maximum(c[-200:-16], 3610.0)
    o[-200:-16] = np.maximum(o[-200:-16], 3610.0)
    h[-16:-12] = [3616.0, 3618.5, 3616.5, 3614.0]
    o[-6], h[-6], l[-6], c[-6] = 3610.5, 3612.0, 3604.5, 3610.0
    for k, (ov, hv, lv, cv) in enumerate([
        (3610.0, 3614.0, 3609.5, 3613.5),
        (3613.5, 3617.5, 3613.0, 3616.8),
        (3616.8, 3620.5, 3616.0, 3619.8),
        (3619.8, 3623.0, 3619.0, 3622.2),
        (3622.2, 3625.0, 3621.5, 3624.5),
    ]):
        idx = -5 + k
        o[idx], h[idx], l[idx], c[idx] = ov, hv, lv, cv
    f_sw = pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=ix)
    h1 = z.aggregate(f_sw, 1, 0)
    qm = evaluate_quantum_state(h1, f_sw)
    assert qm["smc"]["sweep_msb"] is not None
    assert qm["smc"]["sweep_msb"]["dir"] == 1
    assert qm["verdict"] == "LONG_CONFIRMED"
    assert qm["regime"] == "SWEEP_MSB_RECLAIM"

    # Flash shock should block cleanly
    f_shock = f_sw.copy()
    f_shock.iloc[-1, f_shock.columns.get_loc("close")] += 75.0
    f_shock.iloc[-1, f_shock.columns.get_loc("high")] += 75.0
    qm_s = evaluate_quantum_state(z.aggregate(f_shock, 1, 0), f_shock)
    assert qm_s["verdict"] == "BLOCKED"
    assert qm_s["block_reason"] == "FLASH_SHOCK_3.2_SIGMA"


def test_v6_tactical_setup_and_chronological_swing_bounce():
    f = _trend_bars(360, slope=0.70, end_utc="2026-12-23T08:00:00Z")
    d = z.scan_one("XAUUSD", f, f.index[-1].to_pydatetime())
    d.update(source="Twelve Data XAU/USD", data_mode="ALTERNATE", stale=False)
    v6 = compute_v6_tactical(f, d, "XAUUSD", f.index[-1].to_pydatetime())
    assert v6["status"] == "SIGNAL_BUY"
    setup = v6["setup_candidate"]
    assert setup is not None
    assert setup["sl"] < setup["entry"] < setup["tp1"] < setup["tp2"]
    assert setup["wkb_reject_pct"] >= 72.0
    assert setup["rr_net"] >= 1.35

    # Case A: Chronological multi-bar replay: fill -> TP1 -> TP2 SWING_HOLD -> 4-bar Swing Trail Stop
    base_px = float(f["close"].iloc[-1])
    ix_ext = pd.date_range(f.index[-1] + pd.Timedelta(minutes=15), periods=8, freq="15min")
    entry = setup["entry"]
    tp1 = setup["tp1"]
    tp2 = setup["tp2"]
    risk_u = setup["risk"]
    high_hold = tp2 + 1.8 * risk_u
    ext_rows = [
        {"open": base_px, "high": base_px + 0.5, "low": min(base_px, entry) - 0.1, "close": entry + 0.4},
        {"open": entry + 0.4, "high": tp1 + 0.5, "low": entry + 0.1, "close": tp1 + 0.2},
        {"open": tp1 + 0.2, "high": tp2 + 1.5, "low": tp1, "close": tp2 + 1.2},
        {"open": tp2 + 1.2, "high": high_hold + 0.5, "low": tp2 + 0.8, "close": high_hold},
        {"open": high_hold, "high": high_hold + 0.6, "low": high_hold - 0.1, "close": high_hold + 0.4},
        {"open": high_hold + 0.4, "high": high_hold + 0.7, "low": high_hold - 0.1, "close": high_hold + 0.5},
        {"open": high_hold + 0.5, "high": high_hold + 0.8, "low": high_hold, "close": high_hold + 0.6},
        {"open": high_hold + 0.6, "high": high_hold + 0.6, "low": tp2 - 0.2, "close": tp2},
    ]
    f_ext = pd.concat([f, pd.DataFrame(ext_rows, index=ix_ext)])

    with tempfile.TemporaryDirectory() as td:
        setups = register_new_setups([], [setup], max_active=1)
        rem, evs = update_symbol_setups_chrono(setups, f_ext.iloc[:-1], daily_dir=td)
        kinds = [e["kind"] for e in evs]
        assert "FILLED" in kinds
        assert "TP1_HIT" in kinds
        assert "SWING_HOLD" in kinds
        assert len(rem) == 1 and rem[0]["state"] == "SWING_HOLD"
        assert rem[0]["sl"] > entry + 1.40 * risk_u
        rem_tr, evs_tr = update_symbol_setups_chrono(rem, f_ext, daily_dir=td)
        assert rem_tr == []
        assert any(e["kind"] == "BE_TRAIL_HIT" for e in evs_tr)

    # Case B: After TP1_HIT (SL at BE+0.1R), M15 prints >=50% upper wick reversing below EMA10 before TP2 -> STRONG_BOUNCE_EXIT
    ix_b = pd.date_range(f.index[-1] + pd.Timedelta(minutes=15), periods=5, freq="15min")
    b_rows = [
        {"open": base_px, "high": base_px + 0.5, "low": min(base_px, entry) - 0.1, "close": entry + 0.4},
        {"open": entry + 0.4, "high": tp1 + 0.5, "low": entry + 0.1, "close": tp1 + 0.2},
        {"open": tp1 + 0.2, "high": entry + 2.1 * risk_u, "low": tp1, "close": entry + 2.0 * risk_u},
        {"open": entry + 2.0 * risk_u, "high": entry + 2.2 * risk_u, "low": entry + 1.25 * risk_u, "close": entry + 1.30 * risk_u},
        {"open": entry + 1.30 * risk_u, "high": entry + 2.30 * risk_u, "low": entry + 0.66 * risk_u, "close": entry + 0.70 * risk_u},
    ]
    f_bounce = pd.concat([f, pd.DataFrame(b_rows, index=ix_b)])

    with tempfile.TemporaryDirectory() as td:
        setups_b = register_new_setups([], [setup], max_active=1)
        rem_b, evs_b = update_symbol_setups_chrono(setups_b, f_bounce.iloc[:-1], daily_dir=td)
        assert len(rem_b) == 1 and rem_b[0]["tp1_hit"] is True

        rem2, evs2 = update_symbol_setups_chrono(rem_b, f_bounce, daily_dir=td)
        assert rem2 == []
        assert any(e["kind"] == "STRONG_BOUNCE_EXIT" for e in evs2)
        day_vn = ix_b[-1].tz_convert("Asia/Ho_Chi_Minh").strftime("%Y-%m-%d")
        logged = load_tracked_day_trades(day_vn, daily_dir=td)
        assert len(logged) == 1
        assert logged[0]["outcome"] == "STRONG_BOUNCE_EXIT"
        assert logged[0]["status"] == "WIN"
        csv_summary = export_daily_csv(logged, day_vn, daily_dir=td)
        dash = format_dashboard_message(day_vn, "Test", logged, csv_summary)
        assert "WIN:" in dash and "1" in dash


def test_amd_png_and_telegram_start_of_day_session_enrichment(tmp_path, monkeypatch):
    orig = af.forecast
    monkeypatch.setattr(af, "forecast", lambda d: orig(d, n=800, ns=400))

    # Test 1: Start-of-day actual NEW_SETUP is an event, not a DAILY_AMD/WAIT blast.
    f_day = _trend_bars(360, slope=0.65, end_utc="2026-12-23T01:00:00Z")
    t_day = f_day.index[-1].to_pydatetime()
    d_day = z.scan_one("XAUUSD", f_day, t_day)
    d_day.update(source="Twelve Data XAU/USD", data_mode="ALTERNATE", stale=False)
    d_day["amd_plan"] = dict(
        daily_open=3810.0,
        asia_low=3795.0,
        asia_high=3825.0,
        asia_eq=3810.0,
        asia_complete=False,
        pdh=3850.0,
        pdl=3780.0,
        htf_zone="PREMIUM",
        bias="BULLISH_CONTEXT",
        amd_phase="A",
        scenario_type="CONTINUATION_PULLBACK",
        retest_zone=[3808.0, 3816.0],
        retest_mid=3812.0,
        target_d=3848.0,
        invalidation_h1=3795.0,
        plan_summary="OB 3,808.00–3,816.00 · Đích D 3,848.00.",
    )
    attach_v6_plan(d_day, f_day, "XAUUSD", t_day, data_dir=tmp_path / "day", offline=False)
    assert d_day["v6_plan"]["status"] == "SIGNAL_BUY"
    assert d_day["v6_active"] is not None
    assert any(ev["kind"] == "NEW_SETUP" for ev in d_day["v6_events"])

    png_path = tmp_path / "amd_card.png"
    assert render_forward(d_day, png_path, f=f_day)
    assert struct.unpack(">II", png_path.read_bytes()[16:24]) == (1600, 1100)

    d_day["snapshot_image"] = "snapshots/XAUUSD_amd_latest.png"
    snap = {"assets": {"XAUUSD": d_day}}
    items, reserve = make_plan(snap, {}, t_day)
    assert len(items) == 1
    cap = items[0]["caption"]
    assert items[0]["require_image"] is False
    assert "SETUP MÔ PHỎNG MỚI" in cap and "AMD NGÀY" not in cap
    assert "v6.0" in cap and "Stoploss:" in cap and "TP1/2:" in cap
    assert "không phải OANDA" in cap
    assert len(cap) <= 1000
    assert "TRẠNG THÁI MÔ HÌNH: WAIT" not in cap

    items2, reserve = make_plan(snap, reserve, t_day + timedelta(minutes=1))
    assert items2 == []

    # Test 2: 14:30 VN sends one consolidated brief plus an actual new event.
    f_eu = _trend_bars(360, slope=0.65, end_utc="2026-12-23T07:30:00Z")
    t_eu = f_eu.index[-1].to_pydatetime()
    d_eu = z.scan_one("XAUUSD", f_eu, t_eu)
    d_eu.update(source="Twelve Data XAU/USD", data_mode="ALTERNATE", stale=False, snapshot_image="snapshots/XAUUSD_amd_latest.png")
    d_eu["amd_plan"] = dict(d_day["amd_plan"], asia_complete=True, amd_phase="M")
    attach_v6_plan(d_eu, f_eu, "XAUUSD", t_eu, data_dir=tmp_path / "eu", offline=False)
    items_eu, _ = make_plan({"assets": {"XAUUSD": d_eu}}, reserve, t_eu)
    assert len(items_eu) == 2
    brief,event = items_eu
    assert "Đầu phiên Âu" in brief["caption"] and "XAUUSD" in brief["caption"]
    assert "v6.0" in event["caption"] and "TP1/2:" in event["caption"] and "mô phỏng" in event["caption"]
    assert len(brief["caption"]) <= 1000 and len(event["caption"]) <= 1000
