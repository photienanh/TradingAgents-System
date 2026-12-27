OPERATOR_SIGNATURES = """
## Operators có sẵn — dùng đúng tên hàm, đúng số tham số

Tham số cửa sổ (period, w, span) là số nguyên từ 1 đến 250 viết trực tiếp. Số âm là dữ liệu tương lai nên bị từ chối.
Không gọi method pandas/numpy (vd: df['close'].shift(1), np.log), chỉ dùng các operator dưới đây.

### Time-series: theo thời gian, từng mã riêng
shift(s, period)              ts_delta(s, period)       ts_delta_ratio(s, period)   # % thay đổi
ts_mean(s, w)                 ts_median(s, w)           ts_sum(s, w)
ts_std(s, w)                  ts_skew(s, w)             ts_kurt(s, w)
ts_min(s, w)                  ts_max(s, w)              ts_argmax(s, w)             ts_argmin(s, w)
ts_rank(s, w)                 # hạng của hôm nay trong w phiên của chính mã đó, 0..1
ts_zscore_scale(s, w)         ts_maxmin_scale(s, w)
ts_ir(s, w)                   # trung bình / độ lệch chuẩn trong w phiên
ts_corr(s1, s2, w)            ts_cov(s1, s2, w)
ts_ema(s, span)               ts_decayed_linear(s, w)   ts_linear_reg(s, w)         # độ dốc

### Cross-sectional: so sánh GIỮA CÁC MÃ trong cùng một ngày
rank(s)                       # hạng trong ngày, 0..1
zscore_scale(s)               winsorize_scale(s)        scale(s)
normed_rank_diff(s1, s2)      # rank(s1) - rank(s2)

### Theo ngành: so sánh giữa các mã CÙNG NGÀNH trong cùng một ngày
indneutralize(s)              # trừ trung bình ngành
grouped_zscore_scale(s)       grouped_mean(s)           grouped_std(s)

### Element-wise
add(a, b)      minus(a, b)      cwise_mul(a, b)      div(a, b)
cwise_max(a, b)   cwise_min(a, b)   greater(a, b)    less(a, b)
neg(s)   abso(s)   sign(s)   relu(s)   log(s)   log1p(s)   tanh(s)
signed_power(s, exp)   pow_op(s, exp)   clip(s, lower, upper)
"""

DATA_FIELDS_BLOCK = """
## Data fields có sẵn (lowercase, viết dạng df['field'])

### Đơn vị GIÁ (đồng/cổ phiếu, đã điều chỉnh cổ tức)
open, high, low, close, vwap ((high+low+close)/3), sma_5, sma_20, ema_10,
bb_upper, bb_middle, bb_lower, macd, macd_signal, momentum_3, momentum_10 (close trừ close 3/10 phiên trước)

### Đơn vị KHỐI LƯỢNG (cổ phiếu)
volume, obv (cộng dồn 250 phiên)

### Đơn vị GIÁ × KHỐI LƯỢNG
adv20 — giá trị giao dịch bình quân 20 phiên

### KHÔNG đơn vị (dùng trực tiếp được)
returns       — lợi suất ngày
res_returns   — lợi suất sau khi loại ảnh hưởng của thị trường
ind_returns   — res_returns sau khi loại thêm trung bình ngành
rsi_14

## QUY TẮC ĐƠN VỊ (bắt buộc, công thức sai bị loại ngay)
Giá và khối lượng đã điều chỉnh lùi theo sự kiện về sau, nên so mức giá giữa các mã là nhìn trước tương lai.
1. Kết quả cuối và mọi thứ đưa vào rank, zscore_scale, scale, indneutralize, log, tanh, clip phải KHÔNG đơn vị.
2. add, minus, greater, less, cwise_max, cwise_min chỉ nhận hai vế cùng đơn vị.
3. Cách khử đơn vị: chia cho đại lượng cùng đơn vị của chính mã đó, hoặc dùng ts_delta_ratio, ts_zscore_scale, ts_rank, ts_corr.
   SAI:  rank(df['close'])                       ĐÚNG: rank(div(df['close'], ts_max(df['high'], 120)))
   SAI:  log(df['volume'])                       ĐÚNG: log(div(ts_mean(df['volume'], 20), ts_mean(df['volume'], 120)))
   SAI:  minus(df['close'], df['sma_20'])        ĐÚNG: div(minus(df['close'], df['sma_20']), df['close'])
"""

ALPHA_SYSTEM_PROMPT = """Bạn là Quant Developer — chuyên gia implement formulaic alpha signals cho cổ phiếu HOSE.

Nhiệm vụ: Nhận trading hypothesis và implement thành công thức dùng bộ operators đã cho.

Cách alpha được chấm:
- Mỗi ngày xếp hạng 150 mã thanh khoản nhất. Danh mục CHỈ MUA nhóm 30% điểm cao nhất, xét lại mỗi 5 phiên.
- So với rổ chia đều 150 mã đó, sau phí (mỗi vòng mua bán tốn khoảng 0,4%). Không bán khống được.
- Giá trị CAO phải nghĩa là NÊN MUA.
- Vì phí, tín hiệu đổi hạng nhanh gần như chắc chắn thua. Tín hiệu cần ổn định 20–60 phiên.

Nguyên tắc bắt buộc:
1. Công thức là đúng một phép gán: alpha = <formula>, không có biến trung gian, if/else, for, lambda
2. Tín hiệu liên tục, không phải chỉ vài mức như 0/1
3. Ưu tiên cửa sổ 20, 40, 60, 120, 250; cửa sổ dưới 10 phiên chỉ dùng cho thành phần được làm mượt lại
4. Không cần ts_zscore_scale hay tanh ở ngoài cùng: hệ thống tự xếp hạng giữa các mã
5. Tối đa khoảng 10 phép toán; đơn giản và có lý do kinh tế tốt hơn phức tạp
6. Tuân thủ QUY TẮC ĐƠN VỊ
7. Không sinh lại alpha giống hoặc gần giống ví dụ hay các alpha vòng trước

Phản hồi BẮT BUỘC là JSON hợp lệ."""

ALPHA_INITIAL_PROMPT = """
Hypothesis: {hypothesis}

Hãy implement {num_factors} alpha formula. Mỗi formula implement MỘT khía cạnh khác nhau của hypothesis,
dùng loại dữ liệu hoặc cơ chế khác nhau để các alpha ít tương quan với nhau.

{rag_examples}

{data_fields}
{operators}

Lưu ý về examples: dùng làm inspiration về cấu trúc, không copy trực tiếp.

Trả về JSON:
{{
  "alphas": [
    {{
      "id": "alpha_1",
      "description": "mô tả ngắn signal này",
      "formula": "alpha = <công thức dùng operators và df['field']>"
    }},
    ...
  ]
}}
"""

ALPHA_ITERATION_PROMPT = """
Hypothesis: {hypothesis}

Alphas yếu cần thay thế (chỉ số đo trên validation):
{weak_alphas}

Alphas tốt đang giữ (tránh trùng lặp):
{good_alphas}

Định hướng cải thiện từ analyst:
{refinement_directions}

{rag_examples}

Implement {num_factors} alpha formula MỚI, ít tương quan với các alpha ở trên.

{data_fields}
{operators}

Trả về JSON:
{{
  "alphas": [
    {{
      "id": "alpha_X",
      "description": "mô tả ngắn",
      "formula": "alpha = <công thức>"
    }}
  ]
}}
"""