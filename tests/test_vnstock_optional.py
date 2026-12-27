"""Chạy trong tiến trình riêng, giả lập máy không cài vnstock."""

import subprocess
import sys

SCRIPT = """
import sys
sys.modules["vnstock"] = sys.modules["vnai"] = None
from tradingagents.datasources import router, vnstock_client
import tradingagents.api.main
assert not vnstock_client.VNSTOCK_AVAILABLE
def broken(*args): raise RuntimeError("yahoo lỗi")
router.VENDOR_METHODS["get_stock_data"] = {
    "yfinance": broken, "vnstock": router.VENDOR_METHODS["get_stock_data"]["vnstock"]}
try:
    router.route_to_vendor("get_stock_data", "FPT", "2026-12-25", 5)
except RuntimeError as exc:
    assert "All vendor implementations failed" in str(exc)
else:
    raise AssertionError("phải báo lỗi")
"""


def test_everything_imports_without_vnstock():
    run = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
