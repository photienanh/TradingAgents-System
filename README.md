# TradingAgents — AI Trading Platform

> Nền tảng giao dịch đa tác nhân AI, tích hợp phân tích kỹ thuật, tâm lý, tin tức, tài chính doanh nghiệp và alpha factor định lượng cho sàn HOSE.

---

## Mục lục

- [Tổng quan](#tổng-quan)
- [Tính năng chính](#tính-năng-chính)
- [Kiến trúc hệ thống](#kiến-trúc-hệ-thống)
  - [Pipeline phân tích (TradingAgents)](#pipeline-phân-tích-tradingagents)
  - [Pipeline Alpha-GPT](#pipeline-alpha-gpt)
  - [Cấu trúc thư mục](#cấu-trúc-thư-mục)
  - [Dữ liệu trong PostgreSQL](#dữ-liệu-trong-postgresql)
- [Cài đặt](#cài-đặt)
  - [Yêu cầu hệ thống](#yêu-cầu-hệ-thống)
  - [Cấu hình biến môi trường](#cấu-hình-biến-môi-trường)
  - [Khởi động](#khởi-động)
  - [Khởi tạo dữ liệu](#khởi-tạo-dữ-liệu)
- [Hướng dẫn sử dụng](#hướng-dẫn-sử-dụng)
  - [Chạy Web App](#chạy-web-app)
  - [Chạy Alpha-GPT Pipeline (CLI)](#chạy-alpha-gpt-pipeline-cli)
  - [API Reference](#api-reference)
  - [Phát triển và kiểm thử](#phát-triển-và-kiểm-thử)
- [Cấu hình nâng cao](#cấu-hình-nâng-cao)

---

## Tổng quan

**TradingAgents** là framework multi-agent LLM cho phân tích và ra quyết định giao dịch cổ phiếu Việt Nam. Hệ thống gồm hai thành phần chính:

1. **TradingAgents Pipeline** — Mạng lưới các AI agent chuyên biệt (Market, Social, News, Fundamentals, Alpha) phân tích lần lượt rồi tranh luận qua nhiều vòng để ra quyết định BUY/SELL/HOLD.

2. **Alpha-GPT Pipeline** — Hệ thống tự động sinh, tối ưu và kiểm định alpha factor theo phương pháp định lượng (LangGraph + Genetic Programming), lưu trữ kết quả vào thư viện alpha và tích hợp tín hiệu vào pipeline phân tích.

---

## Tính năng chính

### Phân tích đa tác nhân
- **Market Analyst** — Phân tích kỹ thuật: OHLCV, SMA/EMA, MACD, RSI, Bollinger Bands, ATR, VWMA, bối cảnh VN30.
- **Social Analyst** — Thu thập và phân tích tâm lý từ diễn đàn F247 và Google News theo mã.
- **News Analyst** — Tổng hợp tin tức doanh nghiệp (CafeF, dự phòng vnstock) và vĩ mô (Vietstock RSS, OpenAI web search).
- **Fundamentals Analyst** — Bảng cân đối kế toán, kết quả kinh doanh, lưu chuyển tiền tệ, chỉ số định giá (P/E, P/B, ROE, ...) từ yfinance, dự phòng vnstock.
- **Alpha Analyst** — Tín hiệu định lượng từ alpha library, báo cáo IC, Sharpe, Return.

### Debate & Decision
- Vòng tranh luận Bull vs Bear Researcher (có thể cấu hình 1–5 vòng).
- Risk Management: 3 góc nhìn Risky / Safe / Neutral trước khi Portfolio Manager ra quyết định cuối.
- Hỗ trợ **Trading Horizon**: Swing Trading (2–7 ngày) hoặc Long-term Investing.

### Alpha-GPT
- Tự động sinh trading hypothesis và công thức alpha factor bằng LLM.
- Tối ưu formula qua Genetic Programming (crossover, mutation).
- Backtesting cross-sectional IC, Sharpe, annualized return trên universe.
- RAG từ thư viện alpha (pgvector + sentence-transformers) để tái sử dụng kinh nghiệm.
- Cập nhật giá và tín hiệu mỗi ngày một lần, sau `ALPHAGPT_DAILY_START_HOUR` giờ, khi mở app hoặc khi bắt đầu một phân tích.

### Web Interface
- Dashboard real-time với sidebar, topbar và 4 section: Home, New Analysis, Sessions, Alpha.
- Bảng giá thị trường kiểu iBoard (VN30/HNX30/HOSE/HNX/UPCOM).
- Streaming log pipeline Alpha-GPT.
- Lưu trữ session phân tích vào PostgreSQL, có thể xem lại và xoá.

### Multi-vendor Data
- Hỗ trợ nhiều nguồn dữ liệu với cơ chế fallback tự động: **yfinance**, **vnstock**, **CafeF**, **Vietstock**, **F247**, **OpenAI web search**.

---

## Kiến trúc hệ thống

### Pipeline phân tích (TradingAgents)

```
START
  │
  ▼
Market Analyst        ◄──► tools
  ▼
Social Analyst        ◄──► tools
  ▼
News Analyst          ◄──► tools
  ▼
Fundamentals Analyst  ◄──► tools
  ▼
Alpha Analyst         (không dùng tools)
  │
  ▼
Bull Researcher ◄──► Bear Researcher       (max_debate_rounds vòng)
  │
  ▼
Research Manager      (Investment Plan)
  │
  ▼
Trader                (Trading Plan)
  │
  ▼
Risky ──► Safe ──► Neutral ──► Risky ...   (max_risk_discuss_rounds vòng)
  │
  ▼
Portfolio Manager     (Final Trade Decision)
  │
  ▼
END
```

Các analyst chạy nối tiếp, analyst không được chọn thì bỏ qua. Tin nhắn được xoá sau mỗi analyst dùng tools, chỉ báo cáo được chuyển tiếp.

### Pipeline Alpha-GPT

```
START
  │
  ▼
data_injector (đọc giá từ PostgreSQL)
  │
  ▼
hypothesis_generator (LLM + RAG từ pgvector)
  │
  ▼
alpha_generator (LLM sinh formula seeds)
  │
  ▼
gp_enhancement (Genetic Programming tối ưu IC)
  │
  ▼
backtest (cross-sectional IC / Sharpe / Return)
  │
  ▼
analyst (LLM review, xác định alpha yếu)
  │
  ▼
persist (PostgreSQL)
  │
  ├─► [should_continue] ──► hypothesis_generator (vòng tiếp)
  └─► END
```

### Cấu trúc thư mục

```
.
├── Makefile                        # Mọi lệnh thường dùng
├── docker-compose.yml              # PostgreSQL (pgvector)
├── requirements.txt
├── tests/                          # pytest, chạy trên database riêng
└── tradingagents/
    ├── agents/                     # Nhóm agent phân tích và ra quyết định
    │   ├── analysts/               # Market, Social, News, Fundamentals, Alpha
    │   ├── researchers/            # Bull, Bear
    │   ├── trader/
    │   ├── risk/                   # Risky, Safe, Neutral
    │   ├── managers/               # Research Manager, Portfolio Manager
    │   └── state.py                # State dùng chung giữa các agent
    ├── workflows/                  # LangGraph nối các agent thành pipeline
    ├── tools/                      # Công cụ mà agent được phép gọi
    ├── datasources/                # Nguồn dữ liệu, router fallback, định dạng chung
    │   ├── router.py               # Chọn vendor và fallback
    │   ├── normalize.py            # Đưa mọi nguồn về cùng một định dạng
    │   ├── market_data.py          # Kho giá trong database: đọc và cập nhật hằng ngày
    │   └── yahoo_finance.py, vnstock_*.py, cafef_news.py, vietstock_news.py, ...
    ├── llm/                        # Provider LLM + fallback
    ├── alpha/                      # Alpha-GPT: agent nghiên cứu alpha
    │   ├── agents/ prompts/ graph.py state.py config.py
    │   ├── engine/                 # Toán tử, kiểm tra công thức, backtest, GP
    │   ├── knowledge/              # RAG: alpha Kakushadze + thư viện alpha
    │   ├── pipeline.py             # Chạy trọn một lượt
    │   └── signals.py              # Tín hiệu hằng ngày theo mã
    ├── services/                   # Phiên phân tích, tiến trình, cập nhật hằng ngày
    ├── database/                   # Kết nối, migrations/*.sql, repositories/ (mọi câu SQL)
    ├── api/                        # FastAPI: main, routes/, schemas
    ├── web/                        # templates/ và static/
    ├── cli/                        # run_alpha, import_data
    └── core/                       # Cấu hình, công thức chỉ báo kỹ thuật
```

### Dữ liệu trong PostgreSQL

| Bảng | Nội dung |
|---|---|
| `tickers`, `daily_prices` | Danh sách mã, ngành và giá theo ngày (chỉ báo được tính khi đọc) |
| `analysis_sessions` | Phiên phân tích và báo cáo |
| `alpha_hypotheses`, `alpha_candidates` | Lịch sử nghiên cứu và backtest của Alpha-GPT |
| `alpha_library` | Alpha đạt chuẩn |
| `alpha_signals` | Tín hiệu theo ngày và mã |
| `alpha_knowledge` | Vector embedding cho RAG |
| `app_state`, `schema_migrations` | Trạng thái ứng dụng, phiên bản schema |

Migration trong `tradingagents/database/migrations/` tự chạy khi khởi động. Muốn đổi schema thì thêm file `.sql` mới có số thứ tự tiếp theo, không sửa file đã áp dụng.

---

## Cài đặt

### Yêu cầu hệ thống

- Python 3.13 (bản mới hơn có thể phải biên dịch numpy khi cài)
- Docker và Docker Compose v2 (chỉ để chạy PostgreSQL), GNU Make
- RAM 8GB khuyến nghị khi chạy Alpha-GPT
- Kết nối internet để lấy dữ liệu và gọi LLM

### Cấu hình biến môi trường

```bash
git clone https://github.com/photienanh/TradingAgents-System
cd TradingAgents-System
cp .env.example .env    # điền ít nhất một API key LLM
```

Không cần đặt `POSTGRES_PASSWORD`: lần chạy `make` đầu tiên tự sinh mật khẩu ngẫu nhiên và ghi vào `.env`. Muốn đổi thì sửa trong `.env` rồi chạy lại `make run`.

### Khởi động

```bash
make run
```

Lệnh này tạo `.venv` và cài thư viện nếu chưa có, bật PostgreSQL trong Docker, đợi database sẵn sàng rồi chạy web app (backend phục vụ luôn frontend). Nhấn `Ctrl+C` để dừng app; `make stop` để dừng database, dữ liệu vẫn được giữ.

| Lệnh | Tác dụng |
|---|---|
| `make run` | Chạy toàn bộ hệ thống |
| `make dev` | Như `run`, tự nạp lại khi sửa code |
| `make db` | Chỉ bật database |
| `make stop` | Dừng database |
| `make import` | Nạp dữ liệu từ `data/` vào database |
| `make alpha` | Chạy Alpha-GPT (`IDEA="..." ITERATIONS=5`) |
| `make test` | Chạy test |
| `make backup` | Sao lưu database vào `data/backups/` |

### Khởi tạo dữ liệu

Đặt CSV lịch sử giá vào `data/market_data/<TICKER>.csv`:

```csv
time,ticker,open,high,low,close,volume,industry
2024-01-02,HPG,27500,28000,27200,27800,15000000,Thép
2024-01-03,HPG,27800,28500,27600,28200,18000000,Thép
```

rồi nạp vào database:

```bash
make import
```

Lệnh này cũng chuyển dữ liệu của phiên bản cũ nếu có (`data/alphagpt.db`, `data/alpha_library.json`, `data/signals/`, `app/data/sessions.db`). File nguồn chỉ được đọc; chạy lại không tạo dữ liệu trùng. Sau đó ứng dụng tự cập nhật phiên mới cho các mã đã có trong database.

---

## Hướng dẫn sử dụng

### Chạy Web App

Sau `make run`, truy cập `http://localhost:8000` (đổi cổng bằng `APP_PORT`). Ứng dụng và database chỉ mở trên localhost vì chưa có đăng nhập.

**Các trang chính:**

| URL | Mô tả |
|-----|-------|
| `/` | Dashboard chính (Home, Analysis, Sessions, Alpha) |
| `/market` | Bảng giá kiểu iBoard real-time |

**Hướng dẫn phân tích cổ phiếu:**

1. Vào mục **New Analysis** trên sidebar.
2. Nhập mã cổ phiếu (ví dụ: `HPG`, `VNM`, `MBB`).
3. Chọn **Trading Horizon**: Swing Trading hoặc Long-term Investing.
4. Chọn các analyst trong team (Market, Social, News, Fundamentals, Alpha).
5. Cấu hình Research Depth và LLM Provider.
6. Nhấn **Start Analysis** và theo dõi tiến trình.
7. Xem kết quả ở các tab: Phân tích hiện tại / Báo cáo tổng hợp / Quyết định.

### Chạy Alpha-GPT Pipeline (CLI)

```bash
make alpha                                  # LLM tự sinh idea
make alpha IDEA="RSI phân kỳ với giá trong xu hướng ngắn hạn" ITERATIONS=5
```

Kết quả được lưu vào các bảng `alpha_hypotheses`, `alpha_candidates` và `alpha_library`.

**Chạy Alpha-GPT qua Web UI:**

1. Vào mục **Alpha** trên sidebar.
2. Chọn tab **Alpha Generator**.
3. Nhập trading idea (hoặc để trống để tự sinh).
4. Chọn số iteration rồi nhấn **Start Generation**.
5. Xem log streaming trực tiếp trong terminal panel.
6. Kết quả xuất hiện ở tab **Library** sau khi hoàn tất.

### API Reference

**Phân tích cổ phiếu:**

```http
POST /api/analyze
Content-Type: application/json

{
  "ticker": "HPG",
  "trading_horizon": "short",
  "analysts": ["market", "social", "news", "fundamentals", "alpha"],
  "research_depth": 1,
  "llm_provider": "openai"
}
```

### Phát triển và kiểm thử

`make dev` để chạy app khi sửa code, `make test` để chạy test (dùng database riêng `<POSTGRES_DB>_test`).

---

## Cấu hình nâng cao

### Thay đổi LLM provider

Mỗi provider dùng đúng một model cho mọi agent (khai báo trong `tradingagents/llm/providers.py`):

| `LLM_PROVIDER` | Model | API key |
|---|---|---|
| `openai` (mặc định) | `gpt-6-luna` | `OPENAI_API_KEY` |
| `openrouter` | `deepseek/deepseek-v4.1-flash-1214` | `OPENROUTER_API_KEY` |
| `deepseek` | `deepseek-flash` (DeepSeek-V4.1-Flash-1214) | `DEEPSEEK_API_KEY` |

Đặt provider chính trong `.env`:

```bash
LLM_PROVIDER=openrouter
```

Hoặc chọn **LLM Provider** trên form phân tích, hay truyền `llm_provider` khi gọi `POST /api/analyze`. Lựa chọn này chỉ áp dụng cho lần phân tích đó; Alpha-GPT luôn dùng `LLM_PROVIDER`.

Khi provider chính lỗi hoặc thiếu API key, hệ thống lần lượt thử các provider còn lại có API key theo thứ tự trong bảng.

### Thay đổi nguồn dữ liệu

Trong `tradingagents/core/config.py`, mỗi loại dữ liệu có thể dùng vendor khác nhau:

```python
"data_vendors": {
    "core_stock_apis":        "yfinance",  # hoặc "vnstock"
    "technical_indicators":   "yfinance",  # tính từ giá trong database
    "fundamental_data":       "yfinance",  # hoặc "vnstock", "openai"
    "news_data":              "cafef",     # hoặc "vnstock", "openai"
    "social_data":            "f247",
    "global_data":            "vietstock", # hoặc "openai"
    "insider_transaction_data": "yfinance",
},
"tool_vendors": {
    "get_news": "cafef, vnstock",          # Dùng nhiều vendor, nối bằng dấu phẩy
},
```

### vnstock (tuỳ chọn, hiện không cài mới được)

Từ 10/11/2026, vnstock thế hệ 4 ngừng hoạt động và gói `vnai` đi kèm đã bị gỡ, nên `requirements.txt` không có vnstock. Môi trường `.venv` đã cài từ trước vẫn dùng được, **đừng xoá**. Khi vắng thư viện này:

- Bảng giá `/market` không có dữ liệu.
- Bối cảnh thị trường thiếu VN-Index và VN30-Index.
- 22 mã trong `VNSTOCK_FALLBACK_TICKERS` (`tradingagents/datasources/market_data.py`) không được cập nhật giá mới.
- yfinance và CafeF không còn vnstock làm nguồn dự phòng.

### Tham số Alpha-GPT

Chỉnh sửa `tradingagents/alpha/config.py`:

```python
@dataclass
class PipelineConfig:
    ic_signal_threshold:  float = 0.02   # IC_OOS tối thiểu để alpha đạt chuẩn
    sharpe_min_threshold: float = 1.0    # Sharpe ratio tối thiểu
    return_min_threshold: float = 0.0    # Annualized return tối thiểu
    test_ratio:           float = 0.3    # Tỷ lệ out-of-sample
    min_sota:             int   = 3      # Số alpha SOTA tối thiểu để dừng
    max_sota:             int   = 5      # Số alpha SOTA tối đa lưu giữ
    corr_threshold:       float = 0.55   # Ngưỡng tương quan để dedup alpha
    gp_iterations:        int   = 15     # Số vòng GP per seed alpha
    population_size:      int   = 6      # Kích thước population trong GP
    rag_top_k:            int   = 5      # Số alpha lấy từ kho tri thức
```
