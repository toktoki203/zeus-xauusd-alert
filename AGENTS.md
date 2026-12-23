# ZEUS Quant v4.3+
- Never substitute a venue silently. OANDA:XAUUSD and OKX BTC-USDT-SWAP are the requested execution references. Twelve Data XAU/USD, BTC/USD, NDX and Yahoo proxies are separate research feeds.
- Only closed candles. No future-dependent features, no external publication or new alerts without authorization.
- Freeze tested formulas and units: M15 W2=24, z on W2 increments; Parkinson/realized .70/.30, drift clamp .35sigma; Student-t df4.5, Poisson .13/day, 60k/30k paths, stress drift .70 and sigma 1.15.
- PASS needs candidate on verified execution venue, net RR>=3, RK>=1.25, WKB rejection>=90%, EV_eff>=.25R, positive validated out-of-sample stress LCB, guard and gamma clearance. These are thresholds, NOT proof of performance. WKB is heuristic. Never populate trade ticket on WAIT. Do not fabricate options, order-book, costs, fill rates or validation.
- Existing Telegram destination approved 23 Dec; do not add destinations or enable unvalidated PASS. No automated trades.
- Run py_compile, --self-test, pytest. Never commit secrets or raw market files.

- Advanced diagnostics must leave absent volume/Options data null. Structural pool/3D morphology are research-only, never actual DOM or a confirmed sweep/MSS. Keep timestamped causal baselines and distinguish 10 verified research-day buckets from fallback rolling range. New radar workflow uses existing approved Telegram destination, never places orders; no credentials or raw data committed. Legacy dispatch route retained; daily summary unchanged.

