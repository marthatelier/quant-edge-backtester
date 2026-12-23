from __future__ import annotations

import numpy as np
import pandas as pd


def sma_crossover_positions(
    close: pd.Series,
    fast_window: int = 10,
    slow_window: int = 30,
    allow_short: bool = False,
) -> pd.Series:
    if fast_window <= 0 or slow_window <= 0:
        raise ValueError("Windows must be positive integers.")
    if fast_window >= slow_window:
        raise ValueError("fast_window must be smaller than slow_window.")

    prices = close.astype(float).copy()
    fast_sma = prices.rolling(fast_window, min_periods=fast_window).mean()
    slow_sma = prices.rolling(slow_window, min_periods=slow_window).mean()

    raw_signal = pd.Series(0.0, index=prices.index, dtype=float)
    valid = fast_sma.notna() & slow_sma.notna()
    raw_signal.loc[valid & (fast_sma > slow_sma)] = 1.0

    if allow_short:
        raw_signal.loc[valid & (fast_sma < slow_sma)] = -1.0

    # Anti-lookahead: sinyal bar t baru aktif di eksekusi bar berikutnya.
    shifted_position = raw_signal.shift(1).fillna(0.0)
    shifted_position.name = "position"
    return shifted_position.replace([np.inf, -np.inf], 0.0)