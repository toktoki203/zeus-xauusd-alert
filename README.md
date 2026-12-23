# zeus_quant_engine — v4.3+ research backend
Private shadow radar for ZEUS. Existing v5 alert and daily summary remain unchanged and active. No live orders.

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

## Shadow radar (approved 23 Dec 2026)
The radar runs every 30 minutes on main plus manual dispatch and its first workflow push. Disable the ZEUS Quant Engine Radar workflow in Actions to pause. Manual dispatch is for the selected branch. Existing Telegram bot and workflows are unchanged. The new workflow has read-only repository permissions and no Telegram send step, and retains its output privately as Actions artifacts for three days. Use the existing Twelve Data secret; legacy alias accepted. Proxy research remains explicitly opt-in (ZEUS_ENABLE_PROXY=1). Local notification code is staged only, not scheduled. A later change to Telegram or Pages requires deliberate cutover; no duplicate sends.
GitHub Pages: keep repo private. Private Pages availability depends on plan and access settings. Do not set public automatically. After rights/access approval select a Pages deployment workflow (branch pushes by GITHUB_TOKEN may not trigger Pages builds). Can use artifacts or local static server until then. GitHub Actions quotas depend on plan; 48 daily runs, not guaranteed free. No live scan or deployment is claimed by offline tests.

## AMD + PNG
Every successful scan renders a 1200×680 PNG from 48 hours of closed candles, with AMD windows, Asia range, open, observed sweep/reclaim, and model quantiles. AMD Open is the first complete Asian-window candle, distinct from broker daily open used by volatility. Incomplete Asia range is provisional; no reversal trigger before complete range and subsequent confirmed sweep/reclaim. No fabricated intersection with missing Gamma. Telegram uses existing credentials, sendPhoto if a current image exists, text-only NO_FEED if not. No test message or new bot. A dated screenshot is not a live quote.

## ZEUS 4.3+ • Terminal 5 tầng

```sh
python -m pip install -r requirements-dashboard.txt
python -m streamlit run zeus_dashboard.py --server.address localhost
```

Chọn mã và bấm Quét. Terminal đọc lại docs/zeus_radar_state.json mỗi 30 giây. Quét mới chạy engine, ghi snapshot và lịch sử dùng chung. Không đưa ứng dụng lên Internet khi chưa có kiểm soát truy cập. Artifact Actions chỉ có HTML tĩnh và dữ liệu, không tự đồng bộ với máy cá nhân. Có thể giải nén snapshot mới vào docs để xem. Snapshot cũ thiếu context cần quét lại.

- XAUUSD và USTEC cần biến môi trường TWELVE_DATA_API_KEY hoặc CSV M15 có timestamp đóng kèm múi giờ, open, high, low, close. Nên dùng ≥ 1.000 nến. BTCUSD ưu tiên OKX perpetual khi không có CSV. Không commit khóa hay CSV riêng.
- Bias là trung bình ba thành phần chặn trong ±1, nhân 100. Drift chia 0,35σ H1, vận tốc EMA5 chia σ M15, thay đổi từ mở phiên chia σ H1. Các biến có tương quan. Ngưỡng ±20 mang tính mô tả. Nhịp dùng phân vị thực nghiệm |v| trên 96 nến trước, dấu v×a xác định nhanh/chậm dần. Khoảng nghỉ phiên có thể ảnh hưởng kết quả.
- HTF dùng tối đa 10 ngày lịch, EQ 45–55%. X nến là vị trí đóng trong 96 nến, Y là thân có dấu chia biên độ, Z là biên độ chia ATR đơn giản 14 nến. RV là căn tổng bình phương log return liên tục. Không suy diễn volume.
- Options chỉ hiển thị cho OKX khớp mã khi còn hạn. data/gamma_levels.json và data/options_surface.json dùng khóa BTCUSD với source, as_of kèm múi giờ (≤24h), instrument BTC-USDT-SWAP, units USDT. Gamma cần put_wall, gamma_flip, call_wall. Surface nhập sabr_alpha, sabr_rho, sabr_nu, dupire_local_vol_pct từ nhà cung cấp. Kiểm tra metadata không chứng minh tính xác thực. Không tự tính IV từ OHLC.
- Giữ ngưỡng engine hiện hành. Đếm điều kiện đạt không cấp quyền đặt lệnh. Kiểm tra bằng python -m pytest -q tests/test_dashboard.py tests/test_zeus_math.py.
