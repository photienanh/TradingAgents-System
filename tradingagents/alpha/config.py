"""
Tập trung tất cả hyperparameters và thresholds của pipeline.
"""
from dataclasses import dataclass

# Phiên bản cách chấm điểm. Alpha chấm bằng phiên bản cũ không được dùng để tính tín hiệu.
METRIC_VERSION = 2


@dataclass
class PipelineConfig:
    # Dữ liệu: chia theo thời gian thành train | validation | test
    start_date: str = "2013-01-01"   # bắt đầu tính điểm; các phiên trước đó chỉ để khởi động cửa sổ
    train_ratio: float = 0.6         # GP và trọng số ghép chỉ học ở đây
    val_ratio: float = 0.2           # chọn alpha và phản hồi cho LLM; phần còn lại là test, LLM không bao giờ thấy

    # Nhóm mã được xét mỗi ngày
    universe_size: int = 150         # số mã thanh khoản nhất
    min_adv: float = 1e9             # giá trị khớp bình quân 20 phiên tối thiểu (đồng)
    min_history_days: int = 60

    # Danh mục: chỉ mua, so với rổ chia đều của nhóm mã
    entry_quantile: float = 0.30     # mua khi vào top 30%
    exit_quantile: float = 0.50      # chỉ bán khi rớt khỏi top 50%
    rebalance_days: int = 5
    excess_vol_window: int = 120     # giảm độ lệch khỏi rổ khi biến động vượt trội cao hơn trung vị quá khứ
    ic_horizon: int = 20

    # Chi phí
    buy_cost: float = 0.0015
    sell_cost: float = 0.0025        # phí 0,15% + thuế bán 0,1%
    price_limit: float = 0.065       # coi như trần/sàn HOSE, không khớp được

    # Ngưỡng đạt chuẩn trên validation, đều sau phí
    min_ir: float = 0.8              # lợi nhuận vượt trội / độ dao động, theo năm
    min_excess_return: float = 0.05
    min_positive_years: float = 0.7
    max_drawdown: float = 0.25       # so với rổ
    # Ngoài ra: vẫn dương khi phí gấp đôi, dương trên train và dương trên test.

    # Sota
    min_sota: int = 1                # đủ số alpha đạt chuẩn thì dừng sớm
    max_sota: int = 5
    corr_threshold: float = 0.7      # tương quan lợi nhuận vượt trội tối đa giữa hai alpha

    # Sinh alpha
    num_seeds_initial: int = 12
    num_seeds_refinement: int = 8

    # GP. Giữ ít thế hệ: chạy lâu làm điểm train tăng nhưng điểm ngoài mẫu giảm.
    gp_generations: int = 3
    gp_offspring: int = 12
    population_size: int = 24
    gp_crossover_prob: float = 0.4
    gp_complexity_penalty: float = 0.01   # trừ vào IR cho mỗi phép toán
    gp_max_size: int = 14
    gp_min_gain: float = 0.1         # IR train phải hơn công thức gốc ngần này mới thay
    gp_seed: int = 0

    # Ghép alpha
    combine_max: int = 15            # số alpha tối đa đưa vào tối ưu trọng số

    # RAG
    rag_top_k: int = 5


DEFAULT_CONFIG = PipelineConfig()
