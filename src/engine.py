from __future__ import annotations

from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 100_000.0
    commission_bps: float = 5.0
    slippage_bps: float = 5.0


def run_backtest(
    close: pd.Series,
    positions: pd.Series,
    config: BacktestConfig = BacktestConfig(),
) -> pd.DataFrame:
    prices = close.astype(float).copy()
    pos = positions.reindex(prices.index).astype(float).fillna(0.0)

    returns = prices.pct_change().fillna(0.0)
    turnover = pos.diff().abs().fillna(pos.abs())

    cost_rate = (config.commission_bps + config.slippage_bps) / 10_000.0
    trading_cost = turnover * cost_rate

    gross_return = pos * returns
    net_return = gross_return - trading_cost
    equity = config.initial_capital * (1.0 + net_return).cumprod()
    peak = equity.cummax()
    drawdown = (equity / peak) - 1.0

    return pd.DataFrame(
        {
            "close": prices,
            "position": pos,
            "turnover": turnover,
            "gross_return": gross_return,
            "trading_cost": trading_cost,
            "net_return": net_return,
            "equity": equity,
            "drawdown": drawdown,
        },
        index=prices.index,
    )