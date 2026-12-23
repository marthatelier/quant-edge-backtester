"""Unduh, cache, dan baca data OHLCV (SQLite).

Semua rentang tanggal bersifat [start, end): `end` tidak ikut diambil.
Data asli dan data sampel dipisahkan lewat kolom `source`.
"""
import argparse
import sqlite3
import sys
import zlib
from contextlib import closing
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import config

COLUMNS = ["open", "high", "low", "close", "volume"]
SCHEMA = """
CREATE TABLE IF NOT EXISTS prices (
    source TEXT, ticker TEXT, date TEXT,
    open REAL, high REAL, low REAL, close REAL, volume REAL,
    PRIMARY KEY (source, ticker, date));
CREATE TABLE IF NOT EXISTS coverage (ticker TEXT, start TEXT, end TEXT);
"""


def connect(db_path: Path = config.DB_PATH) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    return conn


def missing_ranges(conn, ticker: str, start: str, end: str) -> list[tuple[str, str]]:
    """Bagian dari [start, end) yang belum pernah diunduh."""
    rows = conn.execute(
        "SELECT start, end FROM coverage WHERE ticker=? AND end>? AND start<? ORDER BY start",
        (ticker, start, end),
    )
    gaps, cursor = [], start
    for covered_start, covered_end in rows:
        if covered_start > cursor:
            gaps.append((cursor, covered_start))
        cursor = max(cursor, covered_end)
    if cursor < end:
        gaps.append((cursor, end))
    return gaps


def download(ticker: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf  # impor lokal agar mode offline tidak membutuhkannya

    df = yf.download(ticker, start=start, end=end, auto_adjust=True,
                     progress=False, multi_level_index=False)
    return df.rename(columns=str.lower).reindex(columns=COLUMNS).dropna()


def save(conn, ticker: str, df: pd.DataFrame, source: str) -> None:
    rows = [(source, ticker, d.strftime("%Y-%m-%d"), *map(float, values))
            for d, *values in df[COLUMNS].itertuples()]
    conn.executemany("INSERT OR REPLACE INTO prices VALUES (?,?,?,?,?,?,?,?)", rows)


def load(conn, ticker: str, start: str, end: str, source: str = "yfinance") -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT date, open, high, low, close, volume FROM prices "
        "WHERE source=? AND ticker=? AND date>=? AND date<? ORDER BY date",
        conn, params=(source, ticker, start, end), index_col="date", parse_dates=["date"],
    )


def get_data(ticker: str, start: str = config.START_DATE, end: str | None = None,
             db_path: Path = config.DB_PATH) -> pd.DataFrame:
    """Ambil data dari cache; unduh hanya rentang yang belum ada."""
    today = date.today().isoformat()
    end = min(end or today, today)  # bar hari ini belum final
    with closing(connect(db_path)) as conn:
        for gap_start, gap_end in missing_ranges(conn, ticker, start, end):
            has_weekdays = np.busday_count(gap_start, gap_end) > 0
            df = download(ticker, gap_start, gap_end) if has_weekdays else None
            if df is not None and df.empty:
                print(f"Peringatan: {ticker} {gap_start}..{gap_end} kosong, "
                      "akan dicoba lagi", file=sys.stderr)
                continue
            with conn:  # harga dan coverage tersimpan dalam satu transaksi
                if df is not None:
                    save(conn, ticker, df, "yfinance")
                conn.execute("INSERT INTO coverage VALUES (?,?,?)",
                             (ticker, gap_start, gap_end))
        result = load(conn, ticker, start, end)
    if result.empty:
        raise RuntimeError(f"Tidak ada data untuk {ticker} ({start}..{end})")
    return result


def generate_sample_data(tickers: list[str] = config.TICKERS, start: str = config.START_DATE,
                         periods: int = 756, db_path: Path = config.DB_PATH,
                         seed: int = 42) -> None:
    """Data OHLCV sintetis yang deterministik untuk pengujian offline."""
    dates = pd.bdate_range(start, periods=periods)
    with closing(connect(db_path)) as conn, conn:
        for ticker in tickers:
            rng = np.random.default_rng([seed, zlib.crc32(ticker.encode())])
            close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, periods)))
            open_ = np.r_[100, close[:-1]] * (1 + rng.normal(0, 0.003, periods))
            spread = np.abs(rng.normal(0, 0.005, (2, periods)))
            df = pd.DataFrame({
                "open": open_,
                "high": np.maximum(open_, close) * (1 + spread[0]),
                "low": np.minimum(open_, close) * (1 - spread[1]),
                "close": close,
                "volume": rng.integers(1_000_000, 5_000_000, periods),
            }, index=dates)
            save(conn, ticker, df, "sample")


def main() -> None:
    parser = argparse.ArgumentParser(description="Data loader quant-edge-backtester")
    parser.add_argument("--init-data", action="store_true", help="isi dan verifikasi database")
    parser.add_argument("--offline", action="store_true", help="pakai data sampel")
    args = parser.parse_args()
    if not args.init_data:
        parser.print_help()
        return
    source = "sample" if args.offline else "yfinance"
    if args.offline:
        generate_sample_data()
    else:
        try:
            for ticker in config.TICKERS:
                get_data(ticker)
        except RuntimeError as error:
            sys.exit(f"GAGAL: {error}. Cek koneksi internet atau pakai --offline.")
    with closing(connect()) as conn:
        for ticker in config.TICKERS:
            df = load(conn, ticker, "0000-01-01", "9999-12-31", source)
            if df.empty:
                sys.exit(f"GAGAL: {ticker} tidak punya data ({source})")
            print(f"OK {ticker} [{source}]: {len(df)} baris, "
                  f"{df.index[0].date()} .. {df.index[-1].date()}")


if __name__ == "__main__":
    main()
