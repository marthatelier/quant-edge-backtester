"""Parameter default proyek."""
from pathlib import Path

TICKERS = ["SPY", "QQQ"]
INITIAL_CAPITAL = 10_000
COMMISSION = 0.001
SLIPPAGE = 0.0005
RISK_FREE_RATE = 0.04

START_DATE = "2018-01-01"
DB_PATH = Path(__file__).parent / "data" / "market_data.db"
