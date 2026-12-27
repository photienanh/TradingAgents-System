-- Giá trị khớp lệnh thật (đồng) theo giá chưa điều chỉnh. NULL: ước lượng bằng close × volume.
-- Cần cho việc chọn nhóm mã thanh khoản trong quá khứ mà không bị cổ tức về sau làm sai lệch.
ALTER TABLE daily_prices ADD COLUMN value DOUBLE PRECISION;

-- Thước đo phiên bản 2: danh mục chỉ mua, sau phí, so với rổ chia đều.
-- Dòng cũ giữ nguyên với metric_version = 1; sharpe_oos/return_oos chỉ còn ý nghĩa với chúng.
ALTER TABLE alpha_candidates
    ADD COLUMN metric_version SMALLINT NOT NULL DEFAULT 1,
    ADD COLUMN ir_train       DOUBLE PRECISION,
    ADD COLUMN ir_val         DOUBLE PRECISION,
    ADD COLUMN ir_test        DOUBLE PRECISION,
    ADD COLUMN excess_return  DOUBLE PRECISION,
    ADD COLUMN max_drawdown   DOUBLE PRECISION,
    ADD COLUMN positive_years DOUBLE PRECISION;

ALTER TABLE alpha_library
    ADD COLUMN metric_version SMALLINT NOT NULL DEFAULT 1,
    ADD COLUMN ir_train       DOUBLE PRECISION,
    ADD COLUMN ir_val         DOUBLE PRECISION,
    ADD COLUMN ir_test        DOUBLE PRECISION,
    ADD COLUMN excess_return  DOUBLE PRECISION,
    ADD COLUMN max_drawdown   DOUBLE PRECISION,
    ADD COLUMN positive_years DOUBLE PRECISION;

ALTER TABLE alpha_signals
    ADD COLUMN percentile    DOUBLE PRECISION,  -- thứ hạng trong nhóm thanh khoản, 1 = tốt nhất
    ADD COLUMN ir_val        DOUBLE PRECISION,
    ADD COLUMN excess_return DOUBLE PRECISION,
    ADD COLUMN reason        TEXT;              -- vì sao không có tín hiệu
