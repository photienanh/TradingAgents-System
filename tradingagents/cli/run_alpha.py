"""
Chạy Alpha-GPT từ dòng lệnh.

    python -m tradingagents.cli.run_alpha                       # LLM tự sinh idea
    python -m tradingagents.cli.run_alpha --idea "Phân kỳ khối lượng và giá" --iterations 5
"""

import argparse
import asyncio
import logging

from tradingagents.alpha.pipeline import run_pipeline
from tradingagents.database.connection import close_pool, run_migrations

NOISY_LOGGERS = (
    "httpx", "httpcore", "urllib3", "sentence_transformers", "transformers",
    "huggingface_hub", "filelock", "openai", "langchain", "langchain_core",
)


def print_summary(state: dict) -> None:
    print(f"\n{'='*60}")
    print("KẾT QUẢ ALPHA-GPT")
    print(f"{'='*60}")
    print(f"Trading idea : {state.get('trading_idea', '')}")
    print(f"Iterations   : {state.get('iteration', 0)}/{state.get('max_iterations', 0)}\n")

    history = state.get("hypothesis_history", [])
    if history:
        print("--- LỊCH SỬ CÁC VÒNG LẶP ---")
        for h in history:
            print(f"\n[Vòng {h.get('iteration', '?')}]")
            print(f"  Hypothesis: {h.get('hypothesis', 'N/A')}")
            if h.get("alpha_summary"):
                print(f"  Alphas    :\n{h['alpha_summary']}")
            print(f"  Summary   : {h.get('round_summary', 'N/A')}")
    else:
        print(f"Hypothesis   : {state.get('hypothesis', 'N/A')}")
        print(f"Analyst      : {state.get('analyst_summary', 'N/A')}")

    sota = state.get("sota_alphas", [])
    if sota:
        print(f"\n{len(sota)} alpha đạt chuẩn, đã lưu vào thư viện:")
        for a in sota:
            print(
                f"  {a.get('id','?')}\n"
                f"  Validation: IR={a['ir_val']:+.2f}  vượt rổ={a['excess_return']:+.1%}/năm  "
                f"sụt giảm={a['max_drawdown']:.0%}\n"
                f"  Test      : IR={a['ir_test']:+.2f}  vượt rổ={a['excess_return_test']:+.1%}/năm\n"
                f"  Description: {a.get('description','')}\n"
                f"  Formula : {a.get('formula','')}\n"
            )
    else:
        print("\nKhông tìm được alpha nào đạt ngưỡng.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Alpha-GPT: tìm alpha factor trên toàn bộ mã")
    parser.add_argument("--idea", default="", help="Trading idea. Bỏ trống để LLM tự sinh.")
    parser.add_argument("--iterations", type=int, default=3, help="Số vòng lặp tối đa (mặc định 3)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-8s %(message)s", datefmt="%H:%M:%S"
    )
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    run_migrations()
    try:
        print_summary(asyncio.run(run_pipeline(args.idea, args.iterations)))
    finally:
        close_pool()


if __name__ == "__main__":
    main()
