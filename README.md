# zeus_quant_engine — v4.3+ research backend
Private migration candidate for ZEUS. Existing v5 alert and daily summary remain on main until intentional cutover. No live orders.

## Pipeline
Closed M15 feed → OHLC/time validation → complete H1/H4 → RK/volatility/AMD/W2/phase guard → 60k MC + 30k stress → fail-closed decision → atomic JSON + event history → dashboard. Telegram uses persisted at-most-once reservations before send. A scheduled run is not guaranteed exactly on the minute.

### Data contract
- OKX public BTC-USDT-SWAP **trade candles**, confirm=1. If unreachable, Twelve Data BTC/USD spot is an explicitly different research feed; XAU/USD Twelve Data is not OANDA, NDX is not execution USTEC. Yahoo GC=F/BTC-USD/^NDX are opt-in proxy only. CSV is replay, never a live execution feed. OANDA exact live connector still absent.
- Twelve Data open times UTC + 15 min; excludes not-yet-closed and freshly closed (<45s) bars. Volume is not inferred if absent. CSV requires explicit timestamps, metadata if available; no mark-price BTC.
- Daily range anchored 17:00 New York for non-BTC research, UTC for BTC. AMD timing as prescribed (calendar month winter/summer, not actual exchange trading sessions).
- Parkinson denominator includes sqrt(max(elapsed hours,6)); realized = std of 60 contiguous-price differences ×2. GK volatility ratio last5/60. Trend_scale=ADX/18, drift from causal EMA distances clipped ±.35σ, W2 exact equal-weight empirical distributions with 24-bar windows; z standardizes W2 increments on preceding 60 increments. Velocity and acceleration EMA5 differences over 3 bars. These are explicit modeling choices where brief does not define them.
- MC log-price, Student-t normalized variance df4.5, centered normal jumps with λ=.13/day, 72h/15m, seeds fixed. Stress reduces drift 30%, raises sigma 15%. Quantiles are model distributions, not win probabilities. Gamma is never fabricated; imported gamma must include as_of/source/exact instrument/units. No live verified WKB structural candidate, after-cost execution model or OOS stress test yet: EV, R:R, WKB rejection, win rate and order fields null; only contextual PRE_EXPANSION on fresh venue-matched OKX, otherwise WAIT. Gate predicates available for future calibrated implementation. No claim of quantum alpha.
- Timestamp of scan and last closed bar distinct. Data stale after 20 minutes at scan; scheduled dashboard can show stale between scans; no ticket even when fresh.

## Test/run
```sh
pip install -r requirements.txt
python -m py_compile zeus_quant_engine.py
python zeus_quant_engine.py --self-test
pytest -q tests/test_zeus_math.py
python zeus_quant_engine.py --once --offline
python -m http.server 8000 --directory docs
```
API: same-origin static JSON at docs/zeus_radar_state.json and docs/signal_history.jsonl (no runtime HTTP server on GitHub Pages).

## Cutover (do not change privacy)
After reviewing this branch, disable existing hourly and daily GitHub workflows before enabling v4.3; avoid duplicate alerts. Set repository secret TWELVE_DATA_API_KEY (legacy TWELVEDATA_API_KEY also accepted). TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID only for known approved destination. Variables: ZEUS_V43_ENABLED=1 to scan on main; ZEUS_ENABLE_PROXY=1 to explicitly permit proxy research. Private run artifacts by default. ZEUS_PUBLISH_DERIVED=1 only after confirming data redistribution rights and intended audience; persists derived snapshots and notification reservations. ZEUS_TELEGRAM_ENABLED=1 separately enables BRIEFING and PRE_EXPANSION; PASS not implemented for live until calibrated evidence exists. No test message is sent. Bot reservations intentionally suppress retries after uncertain deliveries.
GitHub Pages: keep repo private. Private Pages availability depends on plan and access settings. Do not set public automatically. After rights/access approval select a Pages deployment workflow (branch pushes by GITHUB_TOKEN may not trigger Pages builds). Can use artifacts or local static server until then. GitHub Actions quotas depend on plan; 48 daily runs, not guaranteed free. No live scan or deployment is claimed by offline tests.

## AMD + PNG
Every successful scan renders a 1200×680 PNG from 48 hours of closed candles, with AMD windows, Asia range, open, observed sweep/reclaim, and model quantiles. AMD Open is the first complete Asian-window candle, distinct from broker daily open used by volatility. Incomplete Asia range is provisional; no reversal trigger before complete range and subsequent confirmed sweep/reclaim. No fabricated intersection with missing Gamma. Telegram uses existing credentials, sendPhoto if a current image exists, text-only NO_FEED if not. No test message or new bot. A dated screenshot is not a live quote.