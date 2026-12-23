# Quant Edge Backtester

Deterministic SMA crossover backtesting framework in Python focused on anti-lookahead execution (`.shift(1)`) and explicit transaction cost modeling (`commission_bps` and `slippage_bps`).

## Project Structure

- `src/`: `data_loader.py`, `signals.py`, `engine.py`, `metrics.py`
- `tests/`: unit tests for determinism, anti-lookahead behavior, transaction costs, and performance metrics
- `scripts/`: `sweep_sma.py` for baseline parameter comparisons

## How to Run

Activate `.venv` first:

```powershell
python -m pytest tests -v
python -m scripts.sweep_sma