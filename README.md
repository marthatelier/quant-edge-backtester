# Quant Edge Backtester

Backtester strategi SMA crossover deterministik di Python dengan fokus pada anti-lookahead (`.shift(1)`) dan simulasi biaya transaksi (`commission_bps` & `slippage_bps`).

## Struktur Proyek

- `src/`: `data_loader.py`, `signals.py`, `engine.py`, `metrics.py`
- `tests/`: unit test determinisme, anti-lookahead, biaya, dan metrik
- `scripts/`: `sweep_sma.py` untuk perbandingan parameter dasar

## Cara Menjalankan

Aktifkan `.venv` terlebih dahulu:

```powershell
python -m pytest tests -v
python -m scripts.sweep_sma
