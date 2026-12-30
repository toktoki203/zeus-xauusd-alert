"""One account quota probe per cycle, at most six one-symbol data requests.

Twelve Data /api_usage costs one credit and reports current_usage, plan_limit,
daily_usage and plan_daily_limit on Basic. API limits reset per minute and
daily at UTC midnight; a quota probe is a point-in-time observation only. If
other producers race this process, a 429 blocks all remaining TD requests
this cycle (no retry/fallback). No claim that this verifies subscription cost.
Source: https://twelvedata.com/docs/advanced/batch-requests
"""
import os
from dataclasses import dataclass

class TDQuotaBlocked(ValueError):
    pass

def _env_cap(name, default, high):
    try:
        val = int(os.getenv(name, str(default)))
        if 0 <= val <= high:
            return val
    except (ValueError, TypeError):
        pass
    return 0

@dataclass
class TDBudget:
    allowed: int
    reason: str
    attempted: int = 0
    blocked: bool = False
    probe_attempted: int = 0

    @classmethod
    def from_usage(cls, payload):
        if not isinstance(payload, dict):
            return cls(0, "QUOTA_UNVERIFIED")
        try:
            u, lim = int(payload["current_usage"]), int(payload["plan_limit"])
            if u < 0 or lim < 1:
                raise ValueError
            # Reserve the probe credit again conservatively in case the
            # provider reports usage before counting the request.
            per_min = max(lim - u - 1, 0)
            local_cap = _env_cap("ZEUS_TD_MAX_SYMBOLS_PER_CYCLE", 6, 6)
            per_day = _env_cap("ZEUS_TD_DAILY_CAP", 800, 800)
            if payload.get("daily_usage") is not None and payload.get("plan_daily_limit") is not None:
                used, day_lim = int(payload["daily_usage"]), int(payload["plan_daily_limit"])
                if used < 0 or day_lim < 1:
                    raise ValueError
                per_day = max(min(day_lim, per_day) - used - 1, 0)
            else:
                # Paid-tier / unknown daily counter: cannot bound claimed $0
                # daily usage across processes, so fail closed unless both are
                # supplied by the provider.
                return cls(0, "QUOTA_DAILY_UNVERIFIED")
            allowed = min(local_cap, per_min, per_day)
            return cls(allowed, "QUOTA_OK" if allowed else "QUOTA_LIMIT")
        except (KeyError, ValueError, TypeError, OverflowError):
            return cls(0, "QUOTA_UNVERIFIED")

    def consume(self):
        if self.blocked or self.attempted >= self.allowed:
            raise TDQuotaBlocked(self.reason if self.reason != "QUOTA_OK" else "QUOTA_CYCLE_LIMIT")
        # Even failed/attempted calls consume the local conservative budget.
        self.attempted += 1

    def block(self):
        self.blocked = True
        self.reason = "PROVIDER_429"

def check_td_budget():
    import requests
    key = os.getenv("TWELVE_DATA_API_KEY") or os.getenv("TWELVEDATA_API_KEY")
    if not key:
        return TDBudget(0, "MISSING_TWELVE_KEY")
    try:
        response = requests.get("https://api.twelvedata.com/api_usage",
                                headers={"Authorization": "apikey " + key},
                                timeout=10)
        if response.status_code == 429:
            return TDBudget(0, "PROVIDER_429", blocked=True, probe_attempted=1)
        response.raise_for_status()
        payload = response.json()
        if payload.get("code") == 429 or str(payload.get("code")) == "429":
            return TDBudget(0, "PROVIDER_429", blocked=True, probe_attempted=1)
        b=TDBudget.from_usage(payload)
        b.probe_attempted=1
        return b
    except (requests.RequestException, ValueError, TypeError, AttributeError):
        return TDBudget(0, "QUOTA_UNVERIFIED", probe_attempted=1)
