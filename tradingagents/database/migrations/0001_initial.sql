CREATE EXTENSION IF NOT EXISTS vector;

-- Dữ liệu thị trường. Chỉ lưu giá gốc; chỉ báo kỹ thuật được tính khi đọc.
CREATE TABLE tickers (
    symbol   TEXT PRIMARY KEY,
    industry TEXT
);

CREATE TABLE daily_prices (
    symbol     TEXT NOT NULL REFERENCES tickers(symbol) ON DELETE CASCADE,
    trade_date DATE NOT NULL,
    open       DOUBLE PRECISION NOT NULL,
    high       DOUBLE PRECISION NOT NULL,
    low        DOUBLE PRECISION NOT NULL,
    close      DOUBLE PRECISION NOT NULL,
    volume     BIGINT NOT NULL,
    PRIMARY KEY (symbol, trade_date)
);

-- Phiên phân tích của nhóm agent giao dịch
CREATE TABLE analysis_sessions (
    session_id TEXT PRIMARY KEY,
    ticker     TEXT,
    status     TEXT,
    created_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    payload    JSONB NOT NULL
);

CREATE TABLE app_state (
    key        TEXT PRIMARY KEY,
    value      JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Lịch sử nghiên cứu của Alpha-GPT
CREATE TABLE alpha_hypotheses (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    thread_id    TEXT NOT NULL,
    trading_idea TEXT NOT NULL,
    hypothesis   TEXT NOT NULL,
    reason       TEXT,
    iteration    INTEGER NOT NULL DEFAULT 0,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX alpha_hypotheses_thread_idx ON alpha_hypotheses (thread_id, iteration);

CREATE TABLE alpha_candidates (
    id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    hypothesis_id BIGINT NOT NULL REFERENCES alpha_hypotheses(id) ON DELETE CASCADE,
    alpha_id      TEXT NOT NULL,
    formula       TEXT,
    description   TEXT,
    status        TEXT,
    ic_is         DOUBLE PRECISION,
    ic_oos        DOUBLE PRECISION,
    sharpe_oos    DOUBLE PRECISION,
    return_oos    DOUBLE PRECISION,
    turnover      DOUBLE PRECISION,
    is_sota       BOOLEAN NOT NULL DEFAULT FALSE,
    details       JSONB NOT NULL DEFAULT '{}'
);
CREATE INDEX alpha_candidates_hypothesis_idx ON alpha_candidates (hypothesis_id);

-- Thư viện alpha đạt chuẩn, dùng để tính tín hiệu hằng ngày
CREATE TABLE alpha_library (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    alpha_id    TEXT NOT NULL,
    formula     TEXT NOT NULL,
    formula_key TEXT NOT NULL UNIQUE,  -- công thức đã chuẩn hoá, để chống trùng
    description TEXT NOT NULL DEFAULT '',
    hypothesis  TEXT NOT NULL DEFAULT '',
    ic_oos      DOUBLE PRECISION,
    sharpe_oos  DOUBLE PRECISION,
    return_oos  DOUBLE PRECISION,
    saved_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE alpha_signals (
    signal_date  DATE NOT NULL,
    ticker       TEXT NOT NULL,
    enabled      BOOLEAN NOT NULL,
    side         TEXT NOT NULL,
    signal_today DOUBLE PRECISION,
    ic_oos       DOUBLE PRECISION,
    sharpe_oos   DOUBLE PRECISION,
    return_oos   DOUBLE PRECISION,
    as_of        TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (signal_date, ticker)
);

-- Kho tri thức cho RAG: alpha Kakushadze + alpha trong thư viện (all-MiniLM-L6-v2, 384 chiều)
CREATE TABLE alpha_knowledge (
    content     TEXT PRIMARY KEY,  -- đoạn văn bản được embed
    alpha_id    TEXT NOT NULL,
    formula     TEXT NOT NULL,
    description TEXT NOT NULL,
    source      TEXT NOT NULL,
    ic_oos      DOUBLE PRECISION,
    embedding   vector(384) NOT NULL
);
