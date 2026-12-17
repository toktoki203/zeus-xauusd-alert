# ZEUS Quant XAUUSD Alert

Nhánh `staging/hourly-alert` lưu hai tệp gốc của bot để rà soát trước khi đưa vào `main`. GitHub Actions chưa chạy theo lịch.

Trước khi kích hoạt: bỏ fallback `GC=F` (vàng futures, không phải XAUUSD spot), xác minh nguồn và thời điểm đóng của nến M15/H1/H4. Twelve Data XAU/USD là một feed spot riêng, không phải TradingView OANDA:XAUUSD. Mô phỏng không phải xác suất thắng đã kiểm định.

Không commit token/API key. Chỉ lưu thông tin xác thực trong GitHub Actions Secrets. Bot chỉ gửi báo cáo, không đặt lệnh.
