# zeus_quant_engine — v4.3+ research backend
Private research radar for ZEUS. Existing Telegram bot credentials retained; daily summary preserved. No live orders.

## Pipeline
Closed M15 feed → OHLC/time validation → complete H1/H4 → RK/volatility/AMD/W2/phase guard → 60k MC + 30k stress → fail-closed decision → atomic JSON + event history → dashboard. Telegram uses persisted at-most-once reservations before send. A scheduled run is not guaranteed exactly on the minute.

### Data contract
- Bybit BTCUSDT linear perpetual **trade candles**, M15 close timestamps with a 45s publication margin and contiguous 2,200-bar history. Crypto never falls back to OKX, Twelve Data, Yahoo, or stale CSV; HTTP error => WAIT; XAU/USD Twelve Data is not OANDA, NDX is not execution USTEC. Yahoo GC=F/BTC-USD/^NDX are opt-in proxy only. CSV is replay, never a live execution feed. OANDA exact live connector still absent.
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

## Telegram cutover (approved by MinD 23 Dec 2026)
The radar runs every 30 minutes on main and supports manual dispatch. The original main.yml path accepts the old external cron caller but invokes the new radar; its old automatic hourly schedule is removed to avoid two competing bot alerts. Daily legacy summary is unchanged. Existing TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are the sole destination. No new credentials. An initial neutral status on first rollout confirms connectivity; regular briefings in the EU/US windows and PRE_EXPANSION only from a verified fresh matching LIVE_API observation. PASS disabled until evidence is calibrated.
Reservations are cached on main before send, 60-minute cooldown + briefing slot dedup, no automatic retry after uncertain delivery. Actions cache can expire/evict; this is best-effort cross-run suppression, not exactly-once delivery. No token or chat ID stored. Private run artifacts retain 3 days; event history is per run, not a continuous weekly ledger. No raw data commit or Pages publish.
GitHub Pages: keep repo private. Private Pages availability depends on plan and access settings. Do not set public automatically. After rights/access approval select a Pages deployment workflow (branch pushes by GITHUB_TOKEN may not trigger Pages builds). Can use artifacts or local static server until then. GitHub Actions quotas depend on plan; 48 daily runs, not guaranteed free. No live scan or deployment is claimed by offline tests.

## AMD + PNG
Every successful scan renders a 1200×680 PNG from 48 hours of closed candles, with AMD windows, Asia range, open, observed sweep/reclaim, and model quantiles. AMD Open is the first complete Asian-window candle, distinct from broker daily open used by volatility. Incomplete Asia range is provisional; no reversal trigger before complete range and subsequent confirmed sweep/reclaim. No fabricated intersection with missing Gamma. Telegram uses existing credentials, sendPhoto if a current image exists, text-only NO_FEED if not. No test message or new bot. A dated screenshot is not a live quote.

## v4.3+ Advanced diagnostics (schema v2)
- `zeus_amd_plan.py`: ten closed observed research-day buckets (not rolling H1 proxy); N/A if fewer than 10. Asia window and sweep states from timestamped confirmed M15. Fair value / reversal reference is not a confirmed reversal. `zeus_diagnostics.py`: 6/24/72 elapsed-hour realized volatility (nonannualized %, coverage explicit), skew/kurtosis; 24-bin structural OHLC profile, volume distribution only if feed provides finite nonnegative volume; TPO approximate per touched M15 range, no L2. 24-point causal morphology (prior 10-day bounds when available, otherwise prior 96-bar range explicitly marked proxy). Candidate archetypes only, no confirmed trade. `zeus_options.py`: strictly declared, exact-instrument manual options parameters, not verified SABR fit or calculated Dupire surface. `data/options_surface.json` default null. `zeus_execution_math.py`: model-only barrier/path score, not calibrated live EV.
- `python zeus_quant_engine.py --plan XAUUSD` displays last saved snapshot without fetching or notifying. 24 morphology points, rule matrix and nested fields added while retaining existing top-level compatibility. The dashboard now displays actual derived data and rotatable projection. Existing bot and shadow schedule remain unchanged; no Telegram or orders from shadow engine.
- Provider data may not have volume; leave null, never substitute 1. Source and last closed timestamp recorded independently of scan time. Supplied example's rolling-24h Asia proxy, synthetic volume, self-calibrating WKB and simultaneous timeout=loss have not been copied. No PASS until exact-feed calibration / costs / OOS stress validation.


## ZEUS Quant 6.1 (private Telegram research)
- Bybit public V5 kline + open interest; M30 constructed only from complete M15 candle pairs. Volume is BTC, OI is both-side total BTC. OI sampled at or before candle close; missing/late OI is unavailable, never synthetic aggressor flow. Price up/OI down may reflect closures or covering, not fake volume proof.
- BTC only in current supported asset inventory. Existing gold and index routes, private Telegram destination, hourly report schedule, and actual execution gates preserved. Legacy BTC trackers from other feeds are retained under BTCUSD_LEGACY_FEED, never replayed on Bybit.
- PUMP WATCH → EXHAUSTION / ARMED SELL WATCH → PUMP_FAIL → MSS_FVG_CONFIRMED: independent causal research, fixed prior 20 closed volume baseline, later closes only, no order or position sizing. New crypto LONG research candidate veto while trap active; short when a trap is active waits for confirmed structure. No claim of calibrated edge.
- Private BTC snapshot now M30 candles + actual volume, watch zones and dated confirmation, OI context. No live image if Bybit refuses access.
