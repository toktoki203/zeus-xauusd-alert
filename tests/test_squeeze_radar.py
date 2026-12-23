from datetime import datetime, timezone

import numpy as np
import pandas as pd

from zeus_squeeze_radar import (
    detect_fast_move,
    evaluate_squeeze_radar,
    format_squeeze_alert,
    linear_coeffs,
    news_window,
    quantum_coeffs,
    should_alert,
)


def _make_m15(n: int = 110, base: float = 2650.0, wide_n: int = 80, tight_step: float = 0.25) -> pd.DataFrame:
    rows = []
    p = base
    rng = np.random.default_rng(7)
    for i in range(n):
        if i < wide_n:
            delta = float(rng.normal(0.0, 2.5))
            o = p
            c = p + delta
            hi = max(o, c) + float(abs(rng.normal(0.0, 2.0)) + 1.5)
            lo = min(o, c) - float(abs(rng.normal(0.0, 2.0)) + 1.5)
        else:
            o = p
            c = p + (tight_step if i % 2 == 0 else -tight_step * 0.6)
            hi = max(o, c) + 0.35
            lo = min(o, c) - 0.35
        rows.append({"datetime": f"2026-12-23T{i // 4:02d}:{(i % 4) * 15:02d}:00Z", "open": o, "high": hi, "low": lo, "close": c})
        p = c
    return pd.DataFrame(rows)


def test_pre_news_compression_triggers_radar():
    df = _make_m15()
    # 13:15 UTC is 15m before 13:30 UTC US release window (Wednesday)
    now_utc = datetime(2026, 12, 23, 13, 15, tzinfo=timezone.utc)
    r = evaluate_squeeze_radar(df, now_utc=now_utc)
    assert r["level"] in {"WATCH", "HIGH"}
    assert r["news"] == "13:30 UTC (+15m)"
    assert r["linear"]["comp"] < 0.70
    assert 0.0 <= r["quantum"]["T_up"] <= 1.0
    assert 0.0 <= r["quantum"]["T_dn"] <= 1.0
    msg = format_squeeze_alert(r)
    assert "ZEUS SQUEEZE RADAR" in msg
    assert "Tránh quét" in msg


def test_bull_and_bear_squeeze_detection():
    df = _make_m15()
    last_c = float(df["close"].iloc[-1])
    bull_bars = pd.DataFrame([
        {"datetime": "2026-12-23T14:00:00Z", "open": last_c, "high": last_c + 6.5, "low": last_c - 0.3, "close": last_c + 6.0},
        {"datetime": "2026-12-23T14:15:00Z", "open": last_c + 6.0, "high": last_c + 12.2, "low": last_c + 5.8, "close": last_c + 11.8},
    ])
    fast_bull = detect_fast_move(pd.concat([df, bull_bars], ignore_index=True))
    assert fast_bull is not None
    assert fast_bull["kind"] == "BULL_SQUEEZE"
    assert fast_bull["range"] >= 10.0

    bear_bars = pd.DataFrame([
        {"datetime": "2026-12-23T14:00:00Z", "open": last_c, "high": last_c + 0.3, "low": last_c - 6.5, "close": last_c - 6.0},
        {"datetime": "2026-12-23T14:15:00Z", "open": last_c - 6.0, "high": last_c - 5.8, "low": last_c - 12.5, "close": last_c - 12.0},
    ])
    fast_bear = detect_fast_move(pd.concat([df, bear_bars], ignore_index=True))
    assert fast_bear is not None
    assert fast_bear["kind"] == "BEAR_SQUEEZE"
    assert fast_bear["range"] >= 10.0


def test_sweep_wick_classification_and_dedup(tmp_path):
    df = _make_m15()
    last_c = float(df["close"].iloc[-1])
    # Sell-side sweep: drops 12 USD then closes back near open
    sweep = pd.DataFrame([
        {"datetime": "2026-12-23T14:00:00Z", "open": last_c, "high": last_c + 0.5, "low": last_c - 12.0, "close": last_c - 0.5},
    ])
    df_sweep = pd.concat([df.iloc[:-2], sweep], ignore_index=True)
    r = evaluate_squeeze_radar(df_sweep, now_utc=datetime(2026, 12, 23, 14, 0, tzinfo=timezone.utc))
    assert r["events"] and r["events"][0]["kind"] == "SELL_SIDE_SWEEP"
    assert r["level"] == "HIGH"

    state_file = str(tmp_path / "squeeze_state.json")
    assert should_alert(r, state_path=state_file) is True
    assert should_alert(r, state_path=state_file) is False


def test_news_window_weekend_ignored():
    sat = datetime(2026, 12, 26, 13, 20, tzinfo=timezone.utc)
    assert news_window(sat) is None
    lin = linear_coeffs(_make_m15())
    qc = quantum_coeffs(_make_m15(), lin)
    assert qc["E_ratio"] >= 0.0
