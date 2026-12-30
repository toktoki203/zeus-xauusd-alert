"""Source-locked, price-free runner preflight; no state, snapshot, tracker or delivery.

Only run against an explicitly authorized account on the intended GitHub runner.
A current feed check is not an execution-venue approval or a backtest.
Exit 0: all eligible requested sources checked; closed markets still deferred.
Exit 2: at least one eligible source failed; no retry or alternative provider.
"""
import argparse
import contextlib
import io
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import zeus_quant_engine as engine
from zeus_market_policy import (
    CORE_SYMBOLS, FOREX_SYMBOLS, SYMBOLS, canonical_symbol, final_close,
    market_status, source_basis,
)
from zeus_td_budget import check_td_budget, TDQuotaBlocked
from zeus_feed_errors import FeedFailure

UTC = timezone.utc
# Only fixed statuses, never exceptions, credentials, provider body, raw bars or
# even latest prices/timestamps, are serialized from this diagnostic path.
_QUOTA_REASONS = {
    "QUOTA_OK", "QUOTA_LIMIT", "QUOTA_UNVERIFIED", "QUOTA_DAILY_UNVERIFIED",
    "MISSING_TWELVE_KEY", "PROVIDER_429", "QUOTA_CYCLE_LIMIT",
}


def _silence_call(fn, *args):
    """Prevent an upstream adapter log from exposing a secret or price."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fn(*args)


def preflight(symbols=CORE_SYMBOLS + FOREX_SYMBOLS, *, clock=None):
    """Validate only market-policy-eligible symbols; preserve existing state.

    This test deliberately uses the production fetch functions and full warm-up
    length. It never calls run_cycle(), computes a setup, writes a file, checks
    Telegram, or publishes data. Forex checks are explicit diagnostic requests,
    not strategy fallback decisions.
    """
    clock = clock or (lambda: datetime.now(UTC))
    t = clock()
    if t.tzinfo is None:
        raise ValueError("Timezone-aware clock required")
    symbols = tuple(dict.fromkeys(canonical_symbol(s) for s in symbols))
    if not symbols or any(s not in SYMBOLS for s in symbols):
        raise ValueError("Unknown preflight symbol")
    result, budget = {}, None
    for sym in symbols:
        policy, _ = market_status(sym, t)
        row = {"basis": source_basis(sym), "market": policy,
               "status": "DEFERRED", "volume": "NOT_CHECKED"}
        result[sym] = row
        if policy not in ("OPEN", "CLOSE_ONLY"):
            if policy != "MARKET_CLOSED":
                row["status"] = "CALENDAR_UNVERIFIED"
            continue
        try:
            if sym == "BTCUSD":
                frame = _silence_call(engine.get_bitget, t)
            else:
                if budget is None:
                    budget = _silence_call(check_td_budget)
                budget.consume()
                try:
                    frame = _silence_call(engine.get_twelve, sym, t)
                except TDQuotaBlocked:
                    budget.block()
                    raise
            latest = frame.index[-1].to_pydatetime()
            observed = clock()
            if latest > observed or latest > t:
                row["status"] = "FUTURE_BAR"
            elif policy == "CLOSE_ONLY" and latest != final_close(sym, t):
                row["status"] = "FINAL_BAR_UNVERIFIED"
            elif observed - latest > pd.Timedelta(minutes=20):
                row["status"] = "STALE"
            else:
                has_volume = "volume" in frame and bool(
                    np.isfinite(frame.volume.to_numpy()).all() and
                    (frame.volume >= 0).all() and frame.volume.sum() > 0
                )
                row["volume"] = ("BITGET_BASE_BTC" if sym == "BTCUSD" else "PROVIDER_REPORTED_UNVERIFIED_TYPE") if has_volume else "UNAVAILABLE_OR_INCOMPLETE"
                if sym=="BTCUSD":
                    from zeus_bitget import evidence
                    row["oi_status"]=evidence(frame)["status"]
                    row["closed_bars"]=len(frame)
                    row["quote_volume"]="BITGET_QUOTE_USDT" if "quote_volume" in frame and np.isfinite(frame.quote_volume.to_numpy()).all() and (frame.quote_volume>=0).all() else "UNAVAILABLE"
                row["status"] = "FEED_OK" if has_volume or sym != "BTCUSD" else "VOLUME_INVALID"
        except TDQuotaBlocked:
            row["status"] = "QUOTA_BLOCKED"
        except FeedFailure as error:
            row["status"] = "FEED_INVALID_OR_UNREACHABLE"
            row.update(error.diagnostic())
        except Exception:
            row["status"] = "FEED_INVALID_OR_UNREACHABLE"
    if not budget:
        quota = "NOT_REQUESTED"
    else:
        quota = budget.reason if budget.reason in _QUOTA_REASONS else "QUOTA_UNVERIFIED"
    failed = [s for s, row in result.items() if row["status"] not in ("DEFERRED", "FEED_OK")]
    checked = [s for s, row in result.items() if row["status"] == "FEED_OK"]
    deferred = [s for s, row in result.items() if row["status"] == "DEFERRED"]
    return {"preflight": "FAILED" if failed else "PARTIAL" if deferred else "ALL_FEEDS_OK",
            "results": result, "checked": checked, "deferred": deferred, "failed": failed,
            "quota": quota,
            "td_symbol_requests": budget.attempted if budget else 0,
            "td_usage_probes": budget.probe_attempted if budget else 0,
            "execution_enabled": False, "telegram_sent": False, "state_written": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", type=canonical_symbol, choices=SYMBOLS,
                        default=CORE_SYMBOLS + FOREX_SYMBOLS)
    args = parser.parse_args()
    try:
        report = preflight(args.symbols)
    except Exception:
        # Never dump stack traces from a production-secret job.
        print(json.dumps({"preflight": "FAILED", "reason": "PREFLIGHT_INTERNAL_ERROR"}))
        return 2
    print(json.dumps(report, indent=2))
    return 2 if report["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
