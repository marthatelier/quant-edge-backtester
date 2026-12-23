from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_metrics(
    backtest_df: pd.DataFrame,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> dict[str, float]:
    if backtest_df.empty:
        return {
            "total_return": 0.0,
            "cagr": 0.0,
            "annualized_volatility": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
            "total_turnover": 0.0,
            "total_cost_drag": 0.0,
        }

    net_returns = backtest_df["net_return"].astype(float)
    equity = backtest_df["equity"].astype(float)
    drawdown = backtest_df["drawdown"].astype(float)

    total_return = float((equity.iloc[-1] / equity.iloc[0]) - 1.0)
    n_periods = len(net_returns)

    if n_periods > 1 and equity.iloc[0] > 0:
        years = n_periods / float(periods_per_year)
        cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)
    else:
        cagr = 0.0

    std_ret = float(net_returns.std(ddof=1)) if n_periods > 1 else 0.0
    ann_vol = float(std_ret * np.sqrt(periods_per_year))

    excess_daily = net_returns - (risk_free_rate / float(periods_per_year))
    if std_ret > 1e-12:
        sharpe = float((excess_daily.mean() / std_ret) * np.sqrt(periods_per_year))
    else:
        sharpe = 0.0

    max_dd = float(drawdown.min())
    total_turnover = float(backtest_df["turnover"].sum())
    total_cost_drag = float(backtest_df["trading_cost"].sum())

    return {
        "total_return": total_return,
        "cagr": cagr,
        "annualized_volatility": ann_vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "total_turnover": total_turnover,
        "total_cost_drag": total_cost_drag,
    }