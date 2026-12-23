import pandas as pd

from src import data_loader as dl


def fake_download(calls):
    def download(ticker, start, end):
        calls.append((start, end))
        dates = pd.bdate_range(start, end, inclusive="left")
        return pd.DataFrame(1.0, index=dates, columns=dl.COLUMNS)
    return download


def test_only_missing_dates_are_downloaded(tmp_path, monkeypatch):
    calls, db = [], tmp_path / "t.db"
    monkeypatch.setattr(dl, "download", fake_download(calls))
    dl.get_data("SPY", "2024-02-01", "2024-03-01", db)
    dl.get_data("SPY", "2024-02-01", "2024-03-01", db)
    df = dl.get_data("SPY", "2024-01-01", "2024-04-01", db)
    assert calls == [("2024-02-01", "2024-03-01"), ("2024-01-01", "2024-02-01"),
                     ("2024-03-01", "2024-04-01")]
    assert len(df) == len(pd.bdate_range("2024-01-01", "2024-03-31"))


def test_empty_download_is_retried(tmp_path, monkeypatch):
    db = tmp_path / "t.db"
    monkeypatch.setattr(dl, "download", lambda *a: pd.DataFrame(columns=dl.COLUMNS))
    try:
        dl.get_data("SPY", "2024-01-01", "2024-02-01", db)
    except RuntimeError:
        pass
    with dl.connect(db) as conn:
        assert dl.missing_ranges(conn, "SPY", "2024-01-01", "2024-02-01")


def test_sample_data_is_valid_and_idempotent(tmp_path):
    db = tmp_path / "t.db"
    for _ in range(2):
        dl.generate_sample_data(["SPY"], periods=50, db_path=db)
    with dl.connect(db) as conn:
        df = dl.load(conn, "SPY", "2000-01-01", "2100-01-01", "sample")
    assert len(df) == 50
    assert (df.high >= df[["open", "close"]].max(axis=1)).all()
    assert (df.low <= df[["open", "close"]].min(axis=1)).all()
