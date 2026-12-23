from __future__ import annotations

import pandas as pd

from src.engine import BacktestConfig, run_backtest
from src.metrics import calculate_metrics
from src.signals import sma_crossover_positions


def build_synthetic_series(periods: int = 250) -> pd.Series:
    idx = pd.date_range("2025-01-01", periods=periods, freq="D")
    values: list[float] = []
    price = 100.0
    for i in range(periods):
        wave = 1.6 if (i // 20) % 2 == 0 else -1.2
        price = max(10.0, price + wave + 0.15)
        values.append(price)
    return pd.Series(values, index=idx, name="close")


def main() -> None:
    close = build_synthetic_series()
    configs = [
        (5, 15, False),
        (10, 30, False),
        (10, 30, True),
        (20, 60, True),
    ]
    bt_cfg = BacktestConfig(
        initial_capital=100_000.0,
        commission_bps=5.0,
        slippage_bps=5.0,
    )

    rows = []
    for fast, slow, allow_short in configs:
        pos = sma_crossover_positions(
            close,
            fast_window=fast,
            slow_window=slow,
            allow_short=allow_short,
        )
        res = run_backtest(close, pos, bt_cfg)
        metrics = calculate_metrics(res)
        rows.append(
            {
                "fast": fast,
                "slow": slow,
                "short": allow_short,
                "total_return": round(metrics["total_return"], 4),
                "sharpe": round(metrics["sharpe_ratio"], 2),
                "max_dd": round(metrics["max_drawdown"], 4),
                "turnover": round(metrics["total_turnover"], 2),
                "cost_drag": round(metrics["total_cost_drag"], 4),
            }
        )

    table = pd.DataFrame(rows)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()