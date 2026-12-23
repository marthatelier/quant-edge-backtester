import pandas as pd

from src.engine import BacktestConfig, run_backtest
from src.metrics import calculate_metrics
from src.signals import sma_crossover_positions


def test_no_lookahead_future_shock_does_not_change_past_equity():
    idx = pd.date_range("2025-01-01", periods=60, freq="D")
    base_close = pd.Series([100.0 + i * 0.5 for i in range(60)], index=idx)
    shocked_close = base_close.copy()
    shocked_close.iloc[45:] = shocked_close.iloc[45:] * 2.5

    cfg = BacktestConfig(commission_bps=5.0, slippage_bps=5.0)
    res_base = run_backtest(base_close, sma_crossover_positions(base_close, 5, 15), cfg)
    res_shock = run_backtest(shocked_close, sma_crossover_positions(shocked_close, 5, 15), cfg)

    pd.testing.assert_series_equal(
        res_base["equity"].iloc[:45],
        res_shock["equity"].iloc[:45],
    )


def test_costs_reduce_ending_equity_and_execution_is_deterministic():
    idx = pd.date_range("2025-01-01", periods=80, freq="D")
    close = pd.Series(
        [100.0 + (10.0 if (i // 12) % 2 == 0 else -8.0) + i * 0.2 for i in range(80)],
        index=idx,
    )
    pos = sma_crossover_positions(close, 5, 15, allow_short=True)

    res_free = run_backtest(close, pos, BacktestConfig(commission_bps=0.0, slippage_bps=0.0))
    res_paid = run_backtest(close, pos, BacktestConfig(commission_bps=10.0, slippage_bps=10.0))
    res_paid_again = run_backtest(close, pos, BacktestConfig(commission_bps=10.0, slippage_bps=10.0))

    assert res_paid["equity"].iloc[-1] < res_free["equity"].iloc[-1]
    pd.testing.assert_frame_equal(res_paid, res_paid_again)


def test_calculate_metrics_flat_and_trending_series():
    idx = pd.date_range("2025-01-01", periods=30, freq="D")
    flat_close = pd.Series([100.0] * 30, index=idx)
    flat_pos = pd.Series([0.0] * 30, index=idx)

    flat_res = run_backtest(flat_close, flat_pos)
    flat_metrics = calculate_metrics(flat_res)

    assert flat_metrics["total_return"] == 0.0
    assert flat_metrics["sharpe_ratio"] == 0.0
    assert flat_metrics["max_drawdown"] == 0.0


def test_calculate_metrics_trending_series_has_nonzero_turnover_and_cost():
    idx = pd.date_range("2025-01-01", periods=120, freq="D")
    close = pd.Series(
        [100.0 + (12.0 if (i // 15) % 2 == 0 else -10.0) + i * 0.3 for i in range(120)],
        index=idx,
    )
    pos = sma_crossover_positions(close, 5, 15, allow_short=True)
    res = run_backtest(close, pos, BacktestConfig(commission_bps=5.0, slippage_bps=5.0))
    metrics = calculate_metrics(res)

    assert metrics["total_turnover"] > 0.0
    assert metrics["total_cost_drag"] > 0.0
    assert metrics["max_drawdown"] <= 0.0