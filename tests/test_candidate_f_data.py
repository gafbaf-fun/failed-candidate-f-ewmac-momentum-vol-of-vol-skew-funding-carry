"""Offline tests for the Candidate F data panel builder."""
import io
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import polars as pl

from ml_bot.candidate_f_data import (
    MACRO_ETF_SYMBOLS,
    CRYPTO_SYMBOLS,
    ALL_SYMBOLS,
    CANDIDATE_F_PANEL_SCHEMA,
    HOLDOUT_CUTOFF_TS_MS,
    historical_yfinance_guard,
    validate_dev_date_range,
    validate_panel_timestamps_and_dates,
    aggregate_crypto_ohlcv_to_nyse,
    check_candidate_f_panel_qa,
    build_candidate_f_panel,
    load_dev_macro_2008_2016,
    load_dev_multi_2020_2023,
)



def _dt(s):
    return str(s)

def _zip_csv(csv_text, name="data.csv"):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr(name, csv_text)
    return stream.getvalue()


def _make_funding_csv(rows):
    header = "calc_time,funding_interval_hours,last_funding_rate"
    lines = [header]
    for event_ms, interval, rate in rows:
        lines.append(f"{int(event_ms)},{int(interval)},{rate}")
    return "\n".join(lines)


def _bars_to_df(bars):
    # bars: list of (symbol, date, open, high, low, close, volume)
    rows = list(bars)
    if not rows:
        return pl.DataFrame({
            "symbol": pl.Series([], dtype=pl.Utf8),
            "date": pl.Series([], dtype=pl.Utf8),
            "open": pl.Series([], dtype=pl.Float64),
            "high": pl.Series([], dtype=pl.Float64),
            "low": pl.Series([], dtype=pl.Float64),
            "close": pl.Series([], dtype=pl.Float64),
            "volume": pl.Series([], dtype=pl.Float64),
        })
    return pl.DataFrame({
        "symbol": pl.Series([r[0] for r in rows]),
        "date": pl.Series([r[1] for r in rows], dtype=pl.Utf8),
        "open": pl.Series([r[2] for r in rows]),
        "high": pl.Series([r[3] for r in rows]),
        "low": pl.Series([r[4] for r in rows]),
        "close": pl.Series([r[5] for r in rows]),
        "volume": pl.Series([r[6] for r in rows], dtype=pl.Float64),
    })


def _make_yf_downloader(bars):
    def downloader(ticker_map, start, end_inclusive):
        out = []
        for ticker, symbol in ticker_map.items():
            for row_sym, d, o, h, l, c, v in bars:
                if row_sym == symbol and d >= start and d <= end_inclusive:
                    out.append((row_sym, d, o, h, l, c, v))
        return _bars_to_df(out)
    return downloader


# ----------------------------------------------------------------------------
# Firewall
# ----------------------------------------------------------------------------

def test_validate_dev_date_range_firewall():
    for bad_end in ("2024-01-01", "2025-06-01"):
        with pytest.raises(ValueError):
            validate_dev_date_range("2020-01-02", bad_end)
    with pytest.raises(ValueError):
        validate_dev_date_range("2020-01-02", None)
    with pytest.raises(ValueError):
        validate_dev_date_range("2020-06-01", "2020-01-01")
    with pytest.raises(ValueError):
        validate_dev_date_range("2020/01/01", "2020-06-01")


def test_build_candidate_f_panel_firewall_no_calls(tmp_path):
    calls = {"yf": 0, "funding": 0}

    def yf_downloader(ticker_map, start, end_inclusive):
        calls["yf"] += 1
        return pl.DataFrame()

    def funding_fetcher(session, binance_symbol, month):
        calls["funding"] += 1
        return b"", 0, "https://example.com/funding.zip"

    for bad_end in ("2024-01-01", "2025-06-01", None):
        with pytest.raises(ValueError):
            build_candidate_f_panel(
                "test", "2020-01-02", bad_end,
                macro_symbols=("SPY",),
                cache_dir=tmp_path / "cache",
                yf_downloader=yf_downloader,
                funding_fetcher=funding_fetcher,
            )
        assert calls["yf"] == 0 and calls["funding"] == 0

    with pytest.raises(ValueError):
        build_candidate_f_panel(
            "test", "2020-06-01", "2020-01-01",
            macro_symbols=("SPY",),
            cache_dir=tmp_path / "cache",
            yf_downloader=yf_downloader,
            funding_fetcher=funding_fetcher,
        )
        assert calls["yf"] == 0 and calls["funding"] == 0

    with pytest.raises(ValueError):
        build_candidate_f_panel(
            "test", "2020/01/01", "2020-06-01",
            macro_symbols=("SPY",),
            cache_dir=tmp_path / "cache",
            yf_downloader=yf_downloader,
            funding_fetcher=funding_fetcher,
        )
        assert calls["yf"] == 0 and calls["funding"] == 0


# ----------------------------------------------------------------------------
# Synthetic Dev 1 macro panel
# ----------------------------------------------------------------------------

def test_dev1_macro_panel(tmp_path):
    bars = [
        ("SPY", "2020-01-02", 300.0, 302.0, 298.0, 301.0, 1000000),
        ("SPY", "2020-01-03", 302.0, 303.0, 300.0, 301.5, 1100000),
        ("SPY", "2020-01-06", 303.0, 304.0, 301.0, 302.5, 1200000),
        ("SPY", "2020-01-07", 304.0, 305.0, 302.0, 303.5, 1150000),
        ("SPY", "2020-01-08", 305.0, 306.0, 303.0, 304.5, 1250000),
        ("USO", "2020-01-02", 40.0, 40.5, 39.5, 40.2, 500000),
        ("USO", "2020-01-03", 40.5, 41.0, 40.0, 40.7, 550000),
        ("USO", "2020-01-06", 41.0, 41.5, 40.5, 41.2, 600000),
        ("USO", "2020-01-07", 41.5, 42.0, 41.0, 41.8, 650000),
        ("USO", "2020-01-08", 42.0, 42.5, 41.5, 42.2, 700000),
        ("UUP", "2020-01-06", 250.0, 251.0, 249.0, 250.5, 800000),
        ("UUP", "2020-01-07", 251.0, 252.0, 250.0, 251.5, 850000),
        ("UUP", "2020-01-08", 252.0, 253.0, 251.0, 252.5, 900000),
    ]

    def yf_downloader(ticker_map, start, end_inclusive):
        out = []
        for ticker, symbol in ticker_map.items():
            for row_sym, d, o, h, l, c, v in bars:
                if row_sym == symbol and d >= start and d <= end_inclusive:
                    out.append((row_sym, d, o, h, l, c, v))
        return _bars_to_df(out)

    def funding_fetcher(session, binance_symbol, month):
        return b"", 0, "https://example.com/funding.zip"

    df, manifest = build_candidate_f_panel(
        "dev1", "2020-01-02", "2020-01-08",
        macro_symbols=("SPY", "USO", "UUP"),
        crypto_symbols=(),
        cache_dir=tmp_path / "cache",
        funding_cache_dir=tmp_path / "funding",
        yf_downloader=yf_downloader,
        funding_fetcher=funding_fetcher,
    )

    assert isinstance(df, pl.DataFrame)
    assert len(df) > 0

    uup = df.filter(pl.col("symbol") == "UUP")
    assert uup.filter(pl.col("date") < _dt("2020-01-06")).height == 0

    spy = df.filter(pl.col("symbol") == "SPY")
    assert spy.filter(pl.col("date") == _dt("2020-01-06")).height == 1

    assert df["is_macro"].all()
    assert (df["funding_sum"] == 0.0).all()
    assert df["funding_day_mean"].is_null().all()
    assert not df["funding_day_mean"].is_nan().any()

    assert len(df) == 13
    spy = df.filter(pl.col("symbol") == "SPY")
    assert spy.filter(pl.col("date") == _dt("2020-01-06"))["expected_days"][0] == 3
    assert df.filter(pl.col("symbol") == "SPY")["asset_class"][0] == "Equity"
    assert df.filter(pl.col("symbol") == "USO")["asset_class"][0] == "Energy"
    assert df.filter(pl.col("symbol") == "UUP")["asset_class"][0] == "FX"


# ----------------------------------------------------------------------------
# Weekend crypto OHLC bucketing
# ----------------------------------------------------------------------------

def test_weekend_crypto_bucketing():
    crypto_df = pl.DataFrame({
        "symbol": pl.Series(["BTC"] * 4),
        "date": pl.Series([
            _dt("2020-01-03"),
            _dt("2020-01-04"),
            _dt("2020-01-05"),
            _dt("2020-01-06"),
        ]),
        "open": pl.Series([100.0, 101.0, 102.0, 103.0]),
        "high": pl.Series([105.0, 106.0, 107.0, 108.0]),
        "low": pl.Series([95.0, 96.0, 97.0, 98.0]),
        "close": pl.Series([104.0, 105.0, 106.0, 107.0]),
        "volume": pl.Series([1000, 1100, 1200, 1300]),
    })
    out = aggregate_crypto_ohlcv_to_nyse(crypto_df, ["2020-01-03", "2020-01-06"])

    assert set(out["date"].to_list()) == {"2020-01-03", "2020-01-06"}

    mon = out.filter(pl.col("date") == _dt("2020-01-06"))
    assert mon.height == 1
    assert mon["n_days_covered"][0] == 3
    assert mon["open"][0] == 101.0
    assert mon["high"][0] == 108.0
    assert mon["low"][0] == 96.0
    assert mon["close"][0] == 107.0
    assert mon["volume"][0] == 1100 + 1200 + 1300


# ----------------------------------------------------------------------------
# Dev 2 multi-asset + funding join
# ----------------------------------------------------------------------------

def test_dev2_multi_asset_funding_join(tmp_path):
    bars = [
        ("SPY", "2020-01-02", 300.0, 302.0, 298.0, 301.0, 1000000),
        ("SPY", "2020-01-03", 302.0, 303.0, 300.0, 301.5, 1100000),
        ("SPY", "2020-01-06", 303.0, 304.0, 301.0, 302.5, 1200000),
        ("SPY", "2020-01-07", 304.0, 305.0, 302.0, 303.5, 1150000),
        ("SPY", "2020-01-08", 305.0, 306.0, 303.0, 304.5, 1250000),
        ("USO", "2020-01-02", 40.0, 40.5, 39.5, 40.2, 500000),
        ("USO", "2020-01-03", 40.5, 41.0, 40.0, 40.7, 550000),
        ("USO", "2020-01-06", 41.0, 41.5, 40.5, 41.2, 600000),
        ("USO", "2020-01-07", 41.5, 42.0, 41.0, 41.8, 650000),
        ("USO", "2020-01-08", 42.0, 42.5, 41.5, 42.2, 700000),
        ("BTC", "2020-01-02", 9000.0, 9100.0, 8900.0, 9050.0, 100000),
        ("BTC", "2020-01-03", 9050.0, 9150.0, 8950.0, 9100.0, 110000),
        ("BTC", "2020-01-04", 9100.0, 9120.0, 9010.0, 9110.0, 112000),
        ("BTC", "2020-01-05", 9110.0, 9180.0, 9020.0, 9100.0, 115000),
        ("BTC", "2020-01-06", 9100.0, 9200.0, 9000.0, 9150.0, 120000),
        ("BTC", "2020-01-07", 9150.0, 9250.0, 9050.0, 9200.0, 115000),
        ("BTC", "2020-01-08", 9200.0, 9300.0, 9100.0, 9250.0, 125000),
        ("SOL", "2020-01-06", 40.0, 41.0, 39.0, 40.5, 50000),
        ("SOL", "2020-01-07", 40.5, 41.5, 40.0, 41.0, 55000),
        ("SOL", "2020-01-08", 41.0, 42.0, 40.5, 41.5, 60000),
    ]

    def yf_downloader(ticker_map, start, end_inclusive):
        out = []
        for ticker, symbol in ticker_map.items():
            for row_sym, d, o, h, l, c, v in bars:
                if row_sym == symbol and d >= start and d <= end_inclusive:
                    out.append((row_sym, d, o, h, l, c, v))
        return _bars_to_df(out)

    start_ms = int(datetime(2020, 1, 1, tzinfo=UTC).timestamp() * 1000)
    rows = []
    for day in range(1, 32):
        d = datetime(2020, 1, day, tzinfo=UTC)
        for hour in (0, 8, 16):
            event = d.timestamp() * 1000 + hour * 3600 * 1000
            rows.append((event, 8, 0.0001))

    def funding_fetcher(session, binance_symbol, month):
        if binance_symbol == "BTCUSDT" and month == "2020-01":
            raw = _zip_csv(_make_funding_csv(rows))
            return raw, 1234567890123, "https://example.com/funding.zip"
        raise FileNotFoundError("unpublished")

    df, manifest = build_candidate_f_panel(
        "dev2", "2020-01-02", "2020-01-08",
        macro_symbols=("SPY", "USO"),
        crypto_symbols=("BTC", "SOL"),
        funding_start_month="2020-01",
        funding_end_month="2020-01",
        cache_dir=tmp_path / "cache",
        funding_cache_dir=tmp_path / "funding",
        yf_downloader=yf_downloader,
        funding_fetcher=funding_fetcher,
    )

    assert isinstance(df, pl.DataFrame)

    sol = df.filter(pl.col("symbol") == "SOL")
    assert sol.filter(pl.col("date") < _dt("2020-01-06")).height == 0

    btc_mon = df.filter((pl.col("symbol") == "BTC") & (pl.col("date") == _dt("2020-01-06")))
    assert btc_mon.height == 1
    assert btc_mon["n_funding_slots"][0] == 9
    assert btc_mon["has_real_funding_8h"][0] is True
    assert btc_mon["funding_sum"][0] == pytest.approx(0.0009)
    assert btc_mon["funding_day_mean"][0] == pytest.approx(0.0003)

    sol_mon = df.filter((pl.col("symbol") == "SOL") & (pl.col("date") == _dt("2020-01-06")))
    assert sol_mon.height == 1
    assert sol_mon["has_real_funding_8h"][0] is False
    assert sol_mon["funding_sum"][0] == 0.0
    assert sol_mon["funding_day_mean"].is_null()[0] and not sol_mon["funding_day_mean"].is_nan()[0]


# ----------------------------------------------------------------------------
# QA large ETF return flag
# ----------------------------------------------------------------------------

def test_qa_large_etf_return_flag(tmp_path):
    bars = [
        ("SPY", "2020-01-02", 300.0, 302.0, 298.0, 301.0, 1000000),
        ("SPY", "2020-01-03", 302.0, 303.0, 300.0, 301.5, 1100000),
        ("USO", "2020-01-02", 40.0, 40.5, 39.5, 40.0, 500000),
        ("USO", "2020-01-03", 28.0, 28.5, 27.5, 28.0, 500000),  # -30%
        ("BTC", "2020-01-02", 9000.0, 9100.0, 8900.0, 9000.0, 100000),
        ("BTC", "2020-01-03", 12150.0, 12200.0, 12000.0, 12150.0, 100000),  # +35%
    ]

    def yf_downloader(ticker_map, start, end_inclusive):
        out = []
        for ticker, symbol in ticker_map.items():
            for row_sym, d, o, h, l, c, v in bars:
                if row_sym == symbol and d >= start and d <= end_inclusive:
                    out.append((row_sym, d, o, h, l, c, v))
        return _bars_to_df(out)

    def funding_fetcher(session, binance_symbol, month):
        raise FileNotFoundError("unpublished")

    df, manifest = build_candidate_f_panel(
        "qa", "2020-01-02", "2020-01-03",
        macro_symbols=("SPY", "USO"),
        crypto_symbols=("BTC",),
        cache_dir=tmp_path / "cache",
        funding_cache_dir=tmp_path / "funding",
        yf_downloader=yf_downloader,
        funding_fetcher=funding_fetcher,
    )

    qa = check_candidate_f_panel_qa(df)
    flags = qa["etf_large_return_flags"]
    assert any(f["symbol"] == "USO" for f in flags)
    assert not any(f["symbol"] == "BTC" for f in flags)


def test_qa_eval_firewall():
    eval_panel = pl.DataFrame({
        "symbol": pl.Series(["SPY"]),
        "date": pl.Series(["2024-01-02"]),
        "open": pl.Series([300.0]),
        "high": pl.Series([301.0]),
        "low": pl.Series([299.0]),
        "close": pl.Series([300.5]),
        "volume": pl.Series([1000000]),
        "expected_days": pl.Series([1]),
        "n_days_covered": pl.Series([1]),
        "n_funding_slots": pl.Series([0]),
        "has_real_funding_8h": pl.Series([False]),
        "funding_sum": pl.Series([0.0]),
        "funding_day_mean": pl.Series([None], dtype=pl.Float64),
        "is_macro": pl.Series([True]),
    })
    with pytest.raises(ValueError):
        check_candidate_f_panel_qa(eval_panel, allow_eval=False)


# ----------------------------------------------------------------------------
# Cache hit & SHA-256 tamper detection
# ----------------------------------------------------------------------------

def test_cache_hit_and_tamper(tmp_path):
    bars = [
        ("SPY", "2020-01-02", 300.0, 302.0, 298.0, 301.0, 1000000),
        ("SPY", "2020-01-03", 302.0, 303.0, 300.0, 301.5, 1100000),
    ]

    def yf_downloader(ticker_map, start, end_inclusive):
        out = []
        for ticker, symbol in ticker_map.items():
            for row_sym, d, o, h, l, c, v in bars:
                if row_sym == symbol and d >= start and d <= end_inclusive:
                    out.append((row_sym, d, o, h, l, c, v))
        return _bars_to_df(out)

    def funding_fetcher(session, binance_symbol, month):
        return b"", 0, "https://example.com/funding.zip"

    calls = {"yf": 0, "funding": 0}

    def counting_yf(ticker_map, start, end_inclusive):
        calls["yf"] += 1
        return yf_downloader(ticker_map, start, end_inclusive)

    def counting_funding(session, binance_symbol, month):
        calls["funding"] += 1
        return b"", 0, "https://example.com/funding.zip"

    df1, manifest1 = build_candidate_f_panel(
        "cache", "2020-01-02", "2020-01-03",
        macro_symbols=("SPY",),
        cache_dir=tmp_path / "cache",
        funding_cache_dir=tmp_path / "funding",
        yf_downloader=counting_yf,
        funding_fetcher=counting_funding,
    )

    df2, manifest2 = build_candidate_f_panel(
        "cache", "2020-01-02", "2020-01-03",
        macro_symbols=("SPY",),
        cache_dir=tmp_path / "cache",
        funding_cache_dir=tmp_path / "funding",
        yf_downloader=counting_yf,
        funding_fetcher=counting_funding,
    )

    assert df2.equals(df1)
    assert calls["yf"] == 1
    assert calls["funding"] == 0

    parquet_path = tmp_path / "cache" / "cache_2020-01-02_2020-01-03.parquet"
    assert parquet_path.exists()
    parquet_path.write_bytes(b"tampered")
    with pytest.raises(ValueError):
        build_candidate_f_panel(
            "cache", "2020-01-02", "2020-01-03",
            macro_symbols=("SPY",),
            cache_dir=tmp_path / "cache",
            funding_cache_dir=tmp_path / "funding",
            yf_downloader=counting_yf,
            funding_fetcher=counting_funding,
        )


# ----------------------------------------------------------------------------
# Warmup start dates
# ----------------------------------------------------------------------------

def test_warmup_start_dates(tmp_path):
    calls = []

    def yf_downloader(ticker_map, start, end_inclusive):
        calls.append((start, end_inclusive))
        if "SPY" in ticker_map.values():
            return _bars_to_df([("SPY", start, 100.0, 101.0, 99.0, 100.5, 1000000.0)])
        return _bars_to_df([])

    def funding_fetcher(session, binance_symbol, month):
        raise FileNotFoundError("unpublished")

    df1, manifest1 = load_dev_macro_2008_2016(cache_dir=tmp_path / "cache1", yf_downloader=yf_downloader)
    assert calls[0] == ("2005-01-03", "2016-12-30")

    df2, manifest2 = load_dev_multi_2020_2023(cache_dir=tmp_path / "cache2", funding_cache_dir=tmp_path / "funding2", yf_downloader=yf_downloader, funding_fetcher=funding_fetcher)
    assert calls[1] == ("2017-11-09", "2023-12-29")


# ----------------------------------------------------------------------------
# Static safety test
# ----------------------------------------------------------------------------

def test_static_safety():
    src = Path(__file__).resolve().parents[1] / "src" / "ml_bot" / "candidate_f_data.py"
    assert src.exists()
    text = src.read_text()
    assert "candidate_d" not in text
    assert "end=None" not in text


def test_weekend_crypto_bucketing_reordered_extra_cols_null_volume():
    crypto_df = pl.DataFrame({
        "date": pl.Series(["2020-01-04", "2020-01-05"], dtype=pl.Utf8),
        "close": pl.Series([11.0, 12.5]),
        "symbol": pl.Series(["BTC", "BTC"]),
        "extra": pl.Series([1.0, 2.0]),
        "volume": pl.Series([None, 5.0], dtype=pl.Float64),
        "low": pl.Series([9.0, 10.0]),
        "high": pl.Series([12.0, 13.0]),
        "open": pl.Series([10.0, 11.0]),
    })
    out = aggregate_crypto_ohlcv_to_nyse(crypto_df, ["2020-01-03", "2020-01-06"])
    assert out.height == 1
    mon = out.filter(pl.col("date") == _dt("2020-01-06"))
    assert mon["n_days_covered"][0] == 2
    assert mon["open"][0] == 10.0
    assert mon["high"][0] == 13.0
    assert mon["low"][0] == 9.0
    assert mon["close"][0] == 12.5
    assert mon["volume"][0] == 5.0


def test_default_yf_downloader_mocked(monkeypatch):
    import pandas as pd
    import ml_bot.candidate_f_data as data_mod

    def _multi_df(ticker_map):
        idx = pd.date_range("2020-01-02", "2020-01-03", freq="D")
        cols = [(c, t) for t in ticker_map.keys() for c in ["Open", "High", "Low", "Close", "Volume"]]
        data = {
            (c, t): pd.Series([1.0, 2.0], index=idx)
            for t in ticker_map.keys()
            for c in ["Open", "High", "Low", "Close", "Volume"]
        }
        return pd.DataFrame(data, index=idx)

    def _single_df(ticker_map):
        idx = pd.date_range("2020-01-02", "2020-01-03", freq="D")
        return pd.DataFrame({
            "Open": [1.0, 2.0],
            "High": [1.5, 2.5],
            "Low": [0.5, 1.5],
            "Close": [1.2, 2.2],
        }, index=idx)

    def _empty_df(ticker_map):
        return pd.DataFrame()

    def _multi_call(tickers, start, end, auto_adjust, progress):
        return _multi_df({"SPY": "SPY", "USO": "USO"})

    monkeypatch.setattr(data_mod.yf, "download", _multi_call)
    df = data_mod._default_yf_downloader({"SPY": "SPY", "USO": "USO"}, "2020-01-02", "2020-01-03")
    assert df.height == 4
    assert set(df["symbol"].to_list()) == {"SPY", "USO"}
    assert df.columns == ["symbol", "date", "open", "high", "low", "close", "volume"]
    assert df["volume"].dtype == pl.Float64

    monkeypatch.setattr(data_mod.yf, "download", lambda *a, **k: _single_df({"SPY": "SPY"}))
    df = data_mod._default_yf_downloader({"SPY": "SPY"}, "2020-01-02", "2020-01-03")
    assert df.height == 2
    assert df["volume"].to_list() == [0.0, 0.0]

    monkeypatch.setattr(data_mod.yf, "download", lambda *a, **k: _empty_df({}))
    df = data_mod._default_yf_downloader({"SPY": "SPY"}, "2020-01-02", "2020-01-03")
    assert df.height == 0
    assert df.columns == ["symbol", "date", "open", "high", "low", "close", "volume"]


def test_cache_requested_symbols_mismatch_raises(tmp_path):
    bars = [
        ("SPY", "2020-01-02", 300.0, 302.0, 298.0, 301.0, 1000000),
        ("SPY", "2020-01-03", 302.0, 303.0, 300.0, 301.5, 1100000),
    ]

    def yf_downloader(ticker_map, start, end_inclusive):
        out = []
        for ticker, symbol in ticker_map.items():
            for row_sym, d, o, h, l, c, v in bars:
                if row_sym == symbol and d >= start and d <= end_inclusive:
                    out.append((row_sym, d, o, h, l, c, v))
        return _bars_to_df(out)

    def funding_fetcher(session, binance_symbol, month):
        return b"", 0, "https://example.com/funding.zip"

    df1, manifest1 = build_candidate_f_panel(
        "sym_check", "2020-01-02", "2020-01-03",
        macro_symbols=("SPY",),
        cache_dir=tmp_path / "cache",
        funding_cache_dir=tmp_path / "funding",
        yf_downloader=yf_downloader,
        funding_fetcher=funding_fetcher,
    )
    with pytest.raises(ValueError):
        build_candidate_f_panel(
            "sym_check", "2020-01-02", "2020-01-03",
            macro_symbols=("SPY", "USO"),
            cache_dir=tmp_path / "cache",
            funding_cache_dir=tmp_path / "funding",
            yf_downloader=yf_downloader,
            funding_fetcher=funding_fetcher,
        )


# ----------------------------------------------------------------------------
# Stage 7 H3 & C1 regressions
# ----------------------------------------------------------------------------

def test_panel_date_vs_ts_ms_holdout_mismatch_raises():
    mismatched = pl.DataFrame({
        "symbol": pl.Series(["SPY"]),
        "date": pl.Series(["2023-12-29"]),
        "ts_ms": pl.Series([HOLDOUT_CUTOFF_TS_MS], dtype=pl.Int64),  # 2024-01-01T00:00:00Z
        "open": pl.Series([300.0]),
        "high": pl.Series([301.0]),
        "low": pl.Series([299.0]),
        "close": pl.Series([300.5]),
        "volume": pl.Series([1000000.0]),
        "expected_days": pl.Series([1]),
        "n_days_covered": pl.Series([1]),
        "n_funding_slots": pl.Series([0]),
        "has_real_funding_8h": pl.Series([False]),
        "funding_sum": pl.Series([0.0]),
        "funding_day_mean": pl.Series([None], dtype=pl.Float64),
        "is_macro": pl.Series([True]),
    })
    with pytest.raises(ValueError):
        validate_panel_timestamps_and_dates(mismatched, label="mismatch_test", allow_eval=False)
    with pytest.raises(ValueError):
        check_candidate_f_panel_qa(mismatched, allow_eval=False)


def test_cache_hit_manifest_max_date_checked_before_sha256(tmp_path, monkeypatch):
    import ml_bot.candidate_f_data as data_mod

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = cache_dir / "bad_manifest_2020-01-02_2020-01-03.parquet"
    manifest_path = cache_dir / "bad_manifest_2020-01-02_2020-01-03_manifest.json"
    parquet_path.write_bytes(b"not-even-hashed")
    manifest_path.write_text(json.dumps({
        "name": "bad_manifest",
        "start": "2020-01-02",
        "end": "2020-01-03",
        "min_date": "2020-01-02",
        "max_date": "2024-01-02",
        "parquet_sha256": "deadbeef",
        "requested_symbols": ["SPY"],
    }))

    def fail_if_called(path):
        pytest.fail(f"_sha256_file must not be called before manifest max_date check: {path}")

    monkeypatch.setattr(data_mod, "_sha256_file", fail_if_called)
    with pytest.raises(ValueError):
        build_candidate_f_panel(
            "bad_manifest", "2020-01-02", "2020-01-03",
            macro_symbols=("SPY",),
            cache_dir=cache_dir,
        )


def test_cold_cache_yfinance_transport_regression(monkeypatch):
    import threading
    import pandas as pd
    import requests
    import yfinance.cache as yf_cache
    import yfinance.data as yf_data
    import yfinance.multi as yf_multi
    import ml_bot.candidate_f_data as data_mod

    recorded: list[tuple[str, dict]] = []
    lock = threading.Lock()

    class _FakeResponse:
        def __init__(self, url: str, payload: dict, status_code: int = 200, text: str | None = None):
            self.url = url
            self._payload = payload
            self.status_code = status_code
            self.text = text if text is not None else json.dumps(payload)
            self.content = self.text.encode("utf-8")
            self.cookies = {}
            self.headers = {"content-type": "application/json"}
            self.ok = 200 <= status_code < 400

        def json(self):
            return self._payload

        def raise_for_status(self):
            if not self.ok:
                raise requests.HTTPError(f"HTTP {self.status_code}")

    def _fake_get(url, params=None, **kwargs):
        url_str = str(url)
        param_dict = dict(params) if params else {}
        with lock:
            recorded.append((url_str, param_dict))
        if "getcrumb" in url_str:
            return _FakeResponse(url_str, {}, text="dummycrumb")
        if "fc.yahoo.com" in url_str:
            return _FakeResponse(url_str, {}, text="ok")
        if "/v8/finance/chart/" in url_str:
            tkr = url_str.split("/v8/finance/chart/")[1].split("?")[0].upper()
            tz = "America/New_York" if tkr == "SPY" else "UTC"
            ts = [1577975400, 1578061800] if tkr == "SPY" else [1577923200, 1578009600]
            payload = {
                "chart": {
                    "result": [{
                        "meta": {
                            "symbol": tkr,
                            "exchangeTimezoneName": tz,
                            "timezone": "EST" if tkr == "SPY" else "UTC",
                            "currency": "USD",
                            "instrumentType": "ETF" if tkr == "SPY" else "CRYPTOCURRENCY",
                            "priceHint": 2,
                            "validRanges": ["1d", "5d", "1mo"],
                        },
                        "timestamp": ts,
                        "indicators": {
                            "quote": [{
                                "open": [300.0, 301.0],
                                "high": [302.0, 303.0],
                                "low": [299.0, 300.0],
                                "close": [301.0, 302.0],
                                "volume": [1000, 1100],
                            }],
                            "adjclose": [{"adjclose": [301.0, 302.0]}],
                        },
                    }],
                    "error": None,
                }
            }
            return _FakeResponse(url_str, payload)
        raise AssertionError(f"Unexpected Yahoo URL requested: {url_str}")

    class _FakeSession(requests.Session):
        def get(self, url, params=None, **kwargs):
            return _fake_get(url, params=params, **kwargs)

    fake_session = _FakeSession()
    yd = yf_data.YfData()
    orig_session = yd._session
    orig_cookie = yd._cookie
    orig_crumb = yd._crumb
    monkeypatch.setattr(yf_cache, "get_tz_cache", lambda: yf_cache._TzCacheDummy())
    monkeypatch.setattr(yf_multi, "new_session", lambda: fake_session)
    monkeypatch.setattr(yf_data, "new_session", lambda: fake_session)
    monkeypatch.setattr(yd, "_session", fake_session)
    monkeypatch.setattr(yd, "_cookie", None)
    monkeypatch.setattr(yd, "_crumb", "dummycrumb")
    try:
        df = data_mod._default_yf_downloader(
            {"SPY": "SPY", "BTC-USD": "BTC"},
            "2020-01-02",
            "2020-01-03",
        )
    finally:
        yd._session = orig_session
        yd._cookie = orig_cookie
        yd._crumb = orig_crumb

    assert df.height == 4
    assert set(df["symbol"].to_list()) == {"SPY", "BTC"}

    chart_calls = []
    for url_str, params in recorded:
        low_url = url_str.lower()
        assert "quotesummary" not in low_url
        assert "/info" not in low_url
        lower_keys = {str(k).lower() for k in params.keys()}
        assert "range" not in lower_keys
        assert "period" not in lower_keys
        if "/v8/finance/chart/" in url_str:
            chart_calls.append((url_str, params))

    assert len(chart_calls) == 2
    max_p2_by_ticker = {
        "SPY": int(pd.Timestamp("2020-01-04", tz="America/New_York").timestamp()),
        "BTC-USD": int(pd.Timestamp("2020-01-04", tz="UTC").timestamp()),
    }
    seen_tickers = set()
    for url_str, params in chart_calls:
        tkr = url_str.split("/v8/finance/chart/")[1].split("?")[0].upper()
        seen_tickers.add(tkr)
        assert isinstance(params["period1"], int) and not isinstance(params["period1"], bool)
        assert isinstance(params["period2"], int) and not isinstance(params["period2"], bool)
        assert params["period1"] < params["period2"] <= max_p2_by_ticker[tkr]
        assert str(params.get("interval", "")).lower() == "1d"
    assert seen_tickers == {"SPY", "BTC-USD"}


def test_historical_yfinance_guard_blocks_forbidden_requests():
    import pandas as pd
    import yfinance as yf
    import yfinance.data as yf_data

    yd = yf_data.YfData()
    p1 = int(pd.Timestamp("2020-01-02", tz="America/New_York").timestamp())
    p2_2024 = int(pd.Timestamp("2024-01-02", tz="America/New_York").timestamp())

    with historical_yfinance_guard("2020-01-03", allowed_tickers={"SPY"}):
        with pytest.raises(ValueError):
            yd.get("https://query1.finance.yahoo.com/v8/finance/chart/SPY", params={"range": "1d", "interval": "1d"})
        with pytest.raises(ValueError):
            yd.get("https://query1.finance.yahoo.com/v10/finance/quoteSummary/SPY", params={"modules": "price"})
        with pytest.raises(ValueError):
            yd.get("https://query1.finance.yahoo.com/v8/finance/chart/AAPL", params={"period1": p1, "period2": p1 + 86400, "interval": "1d"})
        with pytest.raises(ValueError):
            yd.get("https://query1.finance.yahoo.com/v8/finance/chart/SPY", params={"period1": p1, "period2": p1 + 86400, "interval": "1h"})
        with pytest.raises(ValueError):
            yd.get("https://query1.finance.yahoo.com/v8/finance/chart/SPY", params={"period1": p1, "period2": p2_2024, "interval": "1d"})
        with pytest.raises(ValueError):
            _ = yf.Ticker("SPY").info
        with pytest.raises(ValueError):
            _ = yf.Ticker("SPY").fast_info


def test_default_yf_downloader_rejects_future_nan_row(monkeypatch):
    import pandas as pd
    import ml_bot.candidate_f_data as data_mod

    idx = pd.to_datetime(["2020-01-02", "2024-01-02"])
    raw = pd.DataFrame(
        {
            ("Open", "SPY"): [300.0, float("nan")],
            ("High", "SPY"): [301.0, float("nan")],
            ("Low", "SPY"): [299.0, float("nan")],
            ("Close", "SPY"): [300.5, float("nan")],
            ("Volume", "SPY"): [1000.0, float("nan")],
        },
        index=idx,
    )
    monkeypatch.setattr(data_mod.yf, "download", lambda *a, **k: raw)
    with pytest.raises(ValueError):
        data_mod._default_yf_downloader({"SPY": "SPY"}, "2020-01-02", "2020-01-03")


# ----------------------------------------------------------------------------
# Stage 7 re-check regressions (C1, H3, H1 data-side)
# ----------------------------------------------------------------------------

def test_c1_guard_blocks_url_query_fragment_and_non_https(monkeypatch):
    import requests
    import yfinance.data as yf_data
    import yfinance.multi as yf_multi

    session_calls = {"count": 0}

    class _ExplodingSession(requests.Session):
        def get(self, url, params=None, **kwargs):
            session_calls["count"] += 1
            raise AssertionError(f"Session must not be reached for blocked URL: {url!r}")

    fake_session = _ExplodingSession()
    yd = yf_data.YfData()
    orig_session = yd._session
    monkeypatch.setattr(yf_multi, "new_session", lambda: fake_session)
    monkeypatch.setattr(yf_data, "new_session", lambda: fake_session)
    monkeypatch.setattr(yd, "_session", fake_session)
    try:
        with historical_yfinance_guard("2020-01-03", allowed_tickers={"SPY"}):
            with pytest.raises(ValueError):
                yd.cache_get(
                    "https://query1.finance.yahoo.com/v8/finance/chart/SPY?range=1d&period2=1800000000",
                    params={"period1": 1577923200, "period2": 1578096000, "interval": "1d"},
                )
            with pytest.raises(ValueError):
                yd.cache_get(
                    "http://query1.finance.yahoo.com/v8/finance/chart/SPY",
                    params={"period1": 1577923200, "period2": 1578096000, "interval": "1d"},
                )
            with pytest.raises(ValueError):
                yd.cache_get(
                    "https://query1.finance.yahoo.com/v8/finance/chart/SPY#x",
                    params={"period1": 1577923200, "period2": 1578096000, "interval": "1d"},
                )
    finally:
        yd._session = orig_session

    assert session_calls["count"] == 0


@pytest.mark.parametrize(
    "start,end,min_date,max_date",
    [
        ("2020-01-02", "2023-12-29", "2024-01-02", "2023-12-29"),
        ("2020-01-02", "2020-01-05", "2020-01-01", "2020-01-05"),
    ],
)
def test_h3_cache_hit_manifest_bounds_checked_before_sha256(tmp_path, monkeypatch, start, end, min_date, max_date):
    import ml_bot.candidate_f_data as data_mod

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    name = "h3_bounds"
    parquet_path = cache_dir / f"{name}_{start}_{end}.parquet"
    manifest_path = cache_dir / f"{name}_{start}_{end}_manifest.json"
    parquet_path.write_bytes(b"not-even-hashed")
    manifest_path.write_text(json.dumps({
        "name": name,
        "start": start,
        "end": end,
        "min_date": min_date,
        "max_date": max_date,
        "row_count": 2,
        "parquet_sha256": "deadbeef",
        "requested_symbols": ["SPY"],
    }))

    sha_calls = {"count": 0}

    def spy_sha256(path):
        sha_calls["count"] += 1
        raise AssertionError(f"_sha256_file must not be called before manifest bounds check: {path}")

    monkeypatch.setattr(data_mod, "_sha256_file", spy_sha256)
    with pytest.raises(ValueError):
        build_candidate_f_panel(
            name, start, end,
            macro_symbols=("SPY",),
            cache_dir=cache_dir,
        )
    assert sha_calls["count"] == 0


def test_h1_aggregate_crypto_has_expected_first_open():
    nyse_dates = ["2020-01-03", "2020-01-06"]
    missing_sat = pl.DataFrame({
        "symbol": pl.Series(["BTC"] * 3),
        "date": pl.Series(["2020-01-03", "2020-01-05", "2020-01-06"], dtype=pl.Utf8),
        "open": pl.Series([100.0, 102.0, 103.0]),
        "high": pl.Series([105.0, 107.0, 108.0]),
        "low": pl.Series([95.0, 97.0, 98.0]),
        "close": pl.Series([104.0, 106.0, 107.0]),
        "volume": pl.Series([1000.0, 1200.0, 1300.0]),
    })
    out_missing = aggregate_crypto_ohlcv_to_nyse(missing_sat, nyse_dates)
    mon_missing = out_missing.filter(pl.col("date") == "2020-01-06")
    assert mon_missing.height == 1
    assert mon_missing["n_days_covered"][0] == 2
    assert mon_missing["has_expected_first_open"][0] is False

    complete = pl.DataFrame({
        "symbol": pl.Series(["BTC"] * 4),
        "date": pl.Series(["2020-01-03", "2020-01-04", "2020-01-05", "2020-01-06"], dtype=pl.Utf8),
        "open": pl.Series([100.0, 101.0, 102.0, 103.0]),
        "high": pl.Series([105.0, 106.0, 107.0, 108.0]),
        "low": pl.Series([95.0, 96.0, 97.0, 98.0]),
        "close": pl.Series([104.0, 105.0, 106.0, 107.0]),
        "volume": pl.Series([1000.0, 1100.0, 1200.0, 1300.0]),
    })
    out_complete = aggregate_crypto_ohlcv_to_nyse(complete, nyse_dates)
    mon_complete = out_complete.filter(pl.col("date") == "2020-01-06")
    assert mon_complete.height == 1
    assert mon_complete["n_days_covered"][0] == 3
    assert mon_complete["has_expected_first_open"][0] is True


def test_variable_interval_funding_survives_cache_reload(tmp_path):
    day = "2022-11-09"
    bars = [
        (symbol, day, 30.0, 32.0, 28.0, 31.0, 100000.0)
        for symbol in ("SPY", "SOL")
    ]
    midnight = int(datetime(2022, 11, 9, tzinfo=UTC).timestamp() * 1000)
    rows = [
        (midnight + hour * 3_600_000, interval, 0.0001)
        for hour, interval in [(0, 4), (4, 4), (8, 4), (12, 4), (16, 4),
                               (18, 2), (20, 2), (22, 2)]
    ]

    def fetch(session, binance_symbol, month):
        return _zip_csv(_make_funding_csv(rows)), midnight, "https://example.com/funding.zip"

    def unexpected_fetch(*args, **kwargs):
        pytest.fail("cache reload attempted a download")

    options = dict(
        macro_symbols=("SPY",), crypto_symbols=("SOL",),
        funding_start_month="2022-11", funding_end_month="2022-11",
        cache_dir=tmp_path / "cache", funding_cache_dir=tmp_path / "funding",
    )
    fresh, _ = build_candidate_f_panel(
        "variable", day, day, **options,
        yf_downloader=_make_yf_downloader(bars), funding_fetcher=fetch,
    )
    cached, _ = build_candidate_f_panel(
        "variable", day, day, **options,
        yf_downloader=unexpected_fetch, funding_fetcher=unexpected_fetch,
    )
    assert cached.equals(fresh)
    sol = cached.filter(pl.col("symbol") == "SOL").row(0, named=True)
    assert sol["n_funding_slots"] == 8
    assert sol["funding_sum"] == pytest.approx(0.0008)
    assert sol["funding_day_mean"] == pytest.approx(0.0008)
    assert sol["has_real_funding_8h"] is True


def test_h1_build_panel_gates_incomplete_crypto_bucket_funding(tmp_path):
    bars = [
        ("SPY", "2020-01-03", 300.0, 302.0, 298.0, 301.0, 1000000.0),
        ("SPY", "2020-01-06", 302.0, 304.0, 300.0, 303.0, 1100000.0),
        ("BTC", "2020-01-03", 9000.0, 9100.0, 8900.0, 9050.0, 100000.0),
        # Saturday 2020-01-04 intentionally missing
        ("BTC", "2020-01-05", 9050.0, 9150.0, 8950.0, 9100.0, 110000.0),
        ("BTC", "2020-01-06", 9100.0, 9200.0, 9000.0, 9150.0, 120000.0),
    ]

    funding_rows = []
    for day in range(1, 32):
        d = datetime(2020, 1, day, tzinfo=UTC)
        for hour in (0, 8, 16):
            funding_rows.append((d.timestamp() * 1000 + hour * 3600 * 1000, 8, 0.0001))

    def funding_fetcher(session, binance_symbol, month):
        if binance_symbol == "BTCUSDT" and month == "2020-01":
            raw = _zip_csv(_make_funding_csv(funding_rows))
            return raw, 1234567890123, "https://example.com/funding.zip"
        raise FileNotFoundError("unpublished")

    df, manifest = build_candidate_f_panel(
        "h1_incomplete", "2020-01-03", "2020-01-06",
        macro_symbols=("SPY",),
        crypto_symbols=("BTC",),
        funding_start_month="2020-01",
        funding_end_month="2020-01",
        cache_dir=tmp_path / "cache",
        funding_cache_dir=tmp_path / "funding",
        yf_downloader=_make_yf_downloader(bars),
        funding_fetcher=funding_fetcher,
    )

    btc_mon = df.filter((pl.col("symbol") == "BTC") & (pl.col("date") == "2020-01-06"))
    assert btc_mon.height == 1
    assert btc_mon["expected_days"][0] == 3
    assert btc_mon["n_days_covered"][0] == 2
    assert btc_mon["n_funding_slots"][0] == 9
    assert btc_mon["has_expected_first_open"][0] is False
    assert btc_mon["has_real_funding_8h"][0] is False
    assert btc_mon["funding_sum"][0] == 0.0
    assert btc_mon["funding_day_mean"][0] is None
    assert manifest["qa"]["incomplete_crypto_bucket_count"] == 1

    import hashlib

    cache = tmp_path / "cache"
    parquet = next(cache.glob("*.parquet"))
    metadata = next(cache.glob("*_manifest.json"))

    def reload_cache():
        return build_candidate_f_panel(
            "h1_incomplete", "2020-01-03", "2020-01-06",
            macro_symbols=("SPY",), crypto_symbols=("BTC",), cache_dir=cache,
            yf_downloader=lambda *_: pytest.fail("unexpected download"),
        )

    assert reload_cache()[0].equals(df)
    for field, value in [
        ("row_count", df.height + 1), ("min_date", "2020-01-06"), ("max_date", "2020-01-03")
    ]:
        metadata.write_text(json.dumps({**manifest, field: value}))
        with pytest.raises(ValueError, match="mismatch manifest"):
            reload_cache()

    partial = (pl.col("symbol") == "BTC") & (pl.col("date") == "2020-01-06")
    for unsafe in [
        df.drop("has_expected_first_open"),
        df.with_columns(pl.col("has_expected_first_open").cast(pl.Int64)),
        df.with_columns(pl.when(~partial).then(pl.col("has_expected_first_open")).alias("has_expected_first_open")),
        df.with_columns(pl.when(~partial).then(pl.col("n_days_covered")).alias("n_days_covered")),
        df.with_columns(pl.when(partial).then(0.002).otherwise(pl.col("funding_sum")).alias("funding_sum")),
        df.with_columns(
            (partial | pl.col("has_real_funding_8h")).alias("has_real_funding_8h"),
            pl.when(partial).then(0.002).otherwise(pl.col("funding_sum")).alias("funding_sum"),
            pl.when(partial).then(0.002 / 3).otherwise(pl.col("funding_day_mean")).alias("funding_day_mean"),
        ),
    ]:
        unsafe.write_parquet(parquet)
        original = parquet.read_bytes()
        metadata.write_text(json.dumps({**manifest, "parquet_sha256": hashlib.sha256(original).hexdigest()}))
        with pytest.raises(ValueError, match="force_refresh=True"):
            reload_cache()
        assert parquet.read_bytes() == original


@pytest.mark.parametrize(
    "count,minimum",
    [(0, None), (-1, None), (1, None)]
    + [(value, "2020-01-02") for value in (0, -1, None, True, 1.0, "1", "missing")],
)
def test_manifest_requires_positive_count_and_bounds_before_hash(tmp_path, monkeypatch, count, minimum):
    stem = "counts_2020-01-02_2020-01-03"
    (tmp_path / f"{stem}.parquet").write_bytes(b"unread")
    manifest = {"min_date": minimum, "max_date": "2020-01-03", "parquet_sha256": "unused"}
    if count != "missing":
        manifest["row_count"] = count
    (tmp_path / f"{stem}_manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr("ml_bot.candidate_f_data._sha256_file", lambda _: pytest.fail("hashed"))
    with pytest.raises(ValueError, match="row_count|min_date"):
        build_candidate_f_panel(
            "counts", "2020-01-02", "2020-01-03", macro_symbols=("SPY",), cache_dir=tmp_path,
        )
