"""Offline tests for the Candidate F funding loader & NYSE bucket aggregator."""
import io
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

import polars as pl

from ml_bot.candidate_f_funding import (
    BINANCE_FUNDING_LISTING_START_MONTH,
    CRYPTO_FUNDING_SYMBOLS,
    FUNDING_BUCKET_SCHEMA,
    MAX_DEV_MONTH,
    aggregate_funding_to_nyse_buckets,
    fetch_symbol_funding_month,
    load_dev_crypto_funding,
    validate_funding_month_range,
)

MONTH = "2020-01"
POST_LISTING_MONTH = "2020-10"


def _zip_csv(csv_text, name="data.csv"):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr(name, csv_text)
    return stream.getvalue()


def _make_funding_csv(month, rows):
    # rows: list of (event_ms, interval_hours, rate)
    header = "calc_time,funding_interval_hours,last_funding_rate"
    lines = [header]
    for event_ms, interval, rate in rows:
        lines.append(f"{event_ms},{interval},{rate}")
    return "\n".join(lines)


def _fake_fetcher(session, binance_symbol, month):
    start = int(datetime(2020, 1, 1, tzinfo=UTC).timestamp() * 1000)
    rows = [
        (start, 8, 0.0001),
        (start + 8 * 3600 * 1000, 8, 0.0002),
        (start + 16 * 3600 * 1000, 8, 0.0003),
    ]
    raw = _zip_csv(_make_funding_csv(month, rows))
    return raw, 1234567890123, "https://example.com/funding.zip"


def _mock_http_404_fetcher(session, binance_symbol, month):
    response = MagicMock(status_code=404)
    exc = requests.HTTPError("404 Not Found")
    exc.response = response
    raise exc


def _mock_http_403_fetcher(body):
    def _fetcher(session, binance_symbol, month):
        response = MagicMock(status_code=403)
        if isinstance(body, bytes):
            response.text = body.decode("utf-8", errors="ignore")
            response.content = body
        else:
            response.text = body
            response.content = body.encode("utf-8") if isinstance(body, str) else b""
        exc = requests.HTTPError("403 Forbidden")
        exc.response = response
        raise exc
    return _fetcher


def _mock_http_500_fetcher(session, binance_symbol, month):
    response = MagicMock(status_code=500)
    exc = requests.HTTPError("500 Internal Server Error")
    exc.response = response
    raise exc


def _file_not_found_fetcher(session, binance_symbol, month):
    raise FileNotFoundError("missing funding archive")


def _tmp_cache(tmp_path):
    return tmp_path / "funding"


# ---------------------------------------------------------------------------
# Firewall
# ---------------------------------------------------------------------------


def test_firewall_rejects_post_dev_month(tmp_path):
    with pytest.raises(ValueError):
        validate_funding_month_range("2023-12", "2024-01")


def test_firewall_rejects_none_end_month():
    with pytest.raises(ValueError):
        validate_funding_month_range("2023-01", None)


def test_firewall_rejects_inverted_range():
    with pytest.raises(ValueError):
        validate_funding_month_range("2023-06", "2023-01")


def test_firewall_rejects_bad_format():
    with pytest.raises(ValueError):
        validate_funding_month_range("2023-13", "2023-12")
    with pytest.raises(ValueError):
        validate_funding_month_range("2023-01", "2023-01-15")


def test_firewall_returns_exact_52_months():
    months = validate_funding_month_range("2019-09", "2023-12")
    assert months == [
        f"{year}-{month:02d}"
        for year in range(2019, 2024)
        for month in range(1, 13)
        if (year, month) >= (2019, 9) and (year, month) <= (2023, 12)
    ]
    assert len(months) == 52
    assert months[0] == "2019-09"
    assert months[-1] == "2023-12"


# ---------------------------------------------------------------------------
# Caching & manifest
# ---------------------------------------------------------------------------


def test_fetch_caches_and_manifest_written(tmp_path):
    cache_dir = _tmp_cache(tmp_path)
    rows, meta = fetch_symbol_funding_month("BTC", MONTH, cache_dir, fetcher=_fake_fetcher)
    assert len(rows) == 3
    assert meta["status"] == "published"
    assert meta["binance_symbol"] == "BTCUSDT"
    assert meta["month"] == MONTH
    assert meta["source_url"] == "https://example.com/funding.zip"
    assert meta["row_count"] == 3

    folder = cache_dir / "BTCUSDT" / MONTH
    assert folder.exists()
    assert (folder / "raw.zip").exists()
    assert (folder / "rows.parquet").exists()
    assert (folder / "meta.json").exists()

    import hashlib
    raw_sha = hashlib.sha256((folder / "raw.zip").read_bytes()).hexdigest()
    assert raw_sha == meta["raw_sha256"]
    parquet_sha = hashlib.sha256((folder / "rows.parquet").read_bytes()).hexdigest()
    assert parquet_sha == meta["parquet_sha256"]


def test_second_call_hits_cache_without_fetcher(tmp_path):
    cache_dir = _tmp_cache(tmp_path)
    calls = []

    def counting_fetcher(session, binance_symbol, month):
        calls.append(month)
        raw = _zip_csv(_make_funding_csv(month, [(int(datetime(2020, 1, 1, tzinfo=UTC).timestamp() * 1000), 8, 0.0001)]))
        return raw, 1, "https://example.com/funding.zip"

    rows1, meta1 = fetch_symbol_funding_month("BTC", MONTH, cache_dir, fetcher=counting_fetcher)
    assert len(calls) == 1
    rows2, meta2 = fetch_symbol_funding_month("BTC", MONTH, cache_dir, fetcher=counting_fetcher)
    assert len(calls) == 1
    assert rows2 == rows1
    assert meta2["status"] == "published"


def test_tampered_raw_zip_raises(tmp_path):
    cache_dir = _tmp_cache(tmp_path)
    fetch_symbol_funding_month("BTC", MONTH, cache_dir, fetcher=_fake_fetcher)
    folder = cache_dir / "BTCUSDT" / MONTH
    (folder / "raw.zip").write_bytes(b"tampered")
    with pytest.raises(ValueError):
        fetch_symbol_funding_month("BTC", MONTH, cache_dir, fetcher=_fake_fetcher)


def test_manifest_written_with_sha256(tmp_path):
    cache_dir = _tmp_cache(tmp_path)
    nyse_dates = ["2020-01-06", "2020-01-07"]
    combined_df, manifest = load_dev_crypto_funding(
        nyse_dates, "2020-01", "2020-01", ("BTC",), cache_dir=cache_dir, fetcher=_fake_fetcher
    )
    assert (cache_dir / "manifest.json").exists()
    manifest_data = json.loads((cache_dir / "manifest.json").read_text())
    assert manifest_data["start_month"] == "2020-01"
    assert manifest_data["end_month"] == "2020-01"
    assert manifest_data["max_month_loaded"] == "2020-01"
    assert manifest_data["symbols"]["BTCUSDT"]["published_months"] == ["2020-01"]
    assert "BTCUSDT" in manifest_data["sha256_by_month"]
    assert manifest_data["sha256_by_month"]["BTCUSDT"]["2020-01"] is not None
    assert manifest_data["nyse_bucket_stats"]["total_bars"] == 2
    assert len(combined_df) == 2


# ---------------------------------------------------------------------------
# Unpublished months
# ---------------------------------------------------------------------------


def test_unpublished_404_recorded(tmp_path):
    cache_dir = _tmp_cache(tmp_path)
    rows, meta = fetch_symbol_funding_month("SOL", POST_LISTING_MONTH, cache_dir, fetcher=_mock_http_404_fetcher)
    assert rows == []
    assert meta["status"] == "unpublished"
    assert meta["symbol"] == "SOLUSDT"
    assert (cache_dir / "SOLUSDT" / POST_LISTING_MONTH / "unpublished.json").exists()

    # second call hits cache
    rows2, meta2 = fetch_symbol_funding_month("SOL", POST_LISTING_MONTH, cache_dir, fetcher=_mock_http_404_fetcher)
    assert rows2 == []
    assert meta2["status"] == "unpublished"


def test_unpublished_file_not_found_recorded(tmp_path):
    cache_dir = _tmp_cache(tmp_path)
    rows, meta = fetch_symbol_funding_month("SOL", POST_LISTING_MONTH, cache_dir, fetcher=_file_not_found_fetcher)
    assert rows == []
    assert meta["status"] == "unpublished"


def test_http_500_propagates(tmp_path):
    cache_dir = _tmp_cache(tmp_path)
    with pytest.raises(requests.HTTPError):
        fetch_symbol_funding_month("SOL", POST_LISTING_MONTH, cache_dir, fetcher=_mock_http_500_fetcher)


def test_unpublished_recorded_in_manifest(tmp_path):
    cache_dir = _tmp_cache(tmp_path)
    nyse_dates = ["2020-10-05"]
    combined_df, manifest = load_dev_crypto_funding(
        nyse_dates, POST_LISTING_MONTH, POST_LISTING_MONTH, ("SOL",), cache_dir=cache_dir, fetcher=_mock_http_404_fetcher
    )
    assert manifest["symbols"]["SOLUSDT"]["unpublished_months"] == [POST_LISTING_MONTH]
    assert manifest["symbols"]["SOLUSDT"]["pre_listing_months"] == []
    assert manifest["symbols"]["SOLUSDT"]["published_months"] == []


@pytest.mark.parametrize(
    "symbol,binance_symbol,month",
    [
        ("SOL", "SOLUSDT", "2020-01"),
        ("ETH", "ETHUSDT", "2019-10"),
        ("BTC", "BTCUSDT", "2019-08"),
    ],
)
def test_pre_listing_skips_fetcher_and_records_status(tmp_path, symbol, binance_symbol, month):
    cache_dir = _tmp_cache(tmp_path)
    calls = 0

    def exploding_fetcher(session, b_sym, m):
        nonlocal calls
        calls += 1
        raise AssertionError("fetcher must not be called for pre-listing month")

    rows, meta = fetch_symbol_funding_month(symbol, month, cache_dir, fetcher=exploding_fetcher)
    assert calls == 0
    assert rows == []
    assert meta["status"] == "pre_listing"
    assert meta["symbol"] == binance_symbol
    assert meta["month"] == month
    assert (cache_dir / binance_symbol / month / "unpublished.json").exists()

    # second call hits cached unpublished.json without calling fetcher
    rows2, meta2 = fetch_symbol_funding_month(symbol, month, cache_dir, fetcher=exploding_fetcher)
    assert calls == 0
    assert rows2 == []
    assert meta2["status"] == "pre_listing"


def test_pre_listing_recorded_separately_in_manifest(tmp_path):
    cache_dir = _tmp_cache(tmp_path)
    calls = 0

    def counting_404_fetcher(session, b_sym, m):
        nonlocal calls
        calls += 1
        return _mock_http_404_fetcher(session, b_sym, m)

    _, manifest = load_dev_crypto_funding(
        ["2020-09-01", "2020-09-02"],
        "2020-08",
        "2020-09",
        ("SOL",),
        cache_dir=cache_dir,
        fetcher=counting_404_fetcher,
    )
    sol_meta = manifest["symbols"]["SOLUSDT"]
    assert sol_meta["pre_listing_months"] == ["2020-08"]
    assert sol_meta["unpublished_months"] == ["2020-08", "2020-09"]
    assert sol_meta["published_months"] == []
    assert calls == 1


@pytest.mark.parametrize(
    "body",
    [
        "<Error><Code>NoSuchKey</Code></Error>",
        "<Error><Code>NoSuchKey</Code><Message>The specified key does not exist.</Message></Error>",
    ],
)
def test_post_listing_403_no_such_key_recorded_as_unpublished(tmp_path, body):
    cache_dir = _tmp_cache(tmp_path)
    fetcher = _mock_http_403_fetcher(body)
    rows, meta = fetch_symbol_funding_month("SOL", POST_LISTING_MONTH, cache_dir, fetcher=fetcher)
    assert rows == []
    assert meta["status"] == "unpublished"
    assert "403 NoSuchKey" in meta["reason"]
    assert (cache_dir / "SOLUSDT" / POST_LISTING_MONTH / "unpublished.json").exists()


@pytest.mark.parametrize(
    "body",
    [
        "<Error><Code>AccessDenied</Code></Error>",
        "<Error><Code>AccessDenied</Code><Message>NoSuchKey</Message></Error>",
        "<Error><Code>InvalidRequest</Code><Message>NoSuchKey</Message></Error>",
        "",
    ],
)
def test_post_listing_403_non_no_such_key_raises(tmp_path, body):
    cache_dir = _tmp_cache(tmp_path)
    fetcher = _mock_http_403_fetcher(body)
    with pytest.raises(requests.HTTPError):
        fetch_symbol_funding_month("SOL", POST_LISTING_MONTH, cache_dir, fetcher=fetcher)
    assert not (cache_dir / "SOLUSDT" / POST_LISTING_MONTH / "unpublished.json").exists()


def test_load_dev_crypto_funding_rejects_eval_nyse_dates_before_mkdir(tmp_path):
    cache_dir = tmp_path / "should_not_exist"
    assert not cache_dir.exists()
    with pytest.raises(ValueError):
        load_dev_crypto_funding(
            ["2024-01-01"],
            "2023-12",
            "2023-12",
            ("BTC",),
            cache_dir=cache_dir,
            fetcher=_fake_fetcher,
        )
    assert not cache_dir.exists()


@pytest.mark.parametrize(
    "bad_event_ms,bad_rate",
    [
        (int(datetime(2020, 2, 1, 0, 0, tzinfo=UTC).timestamp() * 1000), 0.0001),  # out of month 2020-01
        (1704067200000, 0.0001),  # 2024-01-01T00:00:00Z holdout cutoff
        (int(datetime(2020, 1, 2, 0, 0, tzinfo=UTC).timestamp() * 1000), float("nan")),  # non-finite rate
    ],
)
def test_cached_parquet_with_invalid_row_raises(tmp_path, bad_event_ms, bad_rate):
    import hashlib
    import pyarrow as pa
    import pyarrow.parquet as pq

    cache_dir = _tmp_cache(tmp_path)
    fetch_symbol_funding_month("BTC", MONTH, cache_dir, fetcher=_fake_fetcher)
    folder = cache_dir / "BTCUSDT" / MONTH
    rows_path = folder / "rows.parquet"
    meta_path = folder / "meta.json"

    bad_table = pa.Table.from_pylist([{"event_ms": bad_event_ms, "rate": bad_rate}])
    pq.write_table(bad_table, rows_path)
    meta = json.loads(meta_path.read_text())
    meta["parquet_sha256"] = hashlib.sha256(rows_path.read_bytes()).hexdigest()
    meta_path.write_text(json.dumps(meta, indent=2))

    with pytest.raises(ValueError):
        fetch_symbol_funding_month("BTC", MONTH, cache_dir, fetcher=_fake_fetcher)


# ---------------------------------------------------------------------------
# Bucket math
# ---------------------------------------------------------------------------


def _ms(date_str, hour=0, minute=0, second=0, millisecond=0):
    year, month_num, day = map(int, date_str.split("-"))
    moment = datetime(year, month_num, day, hour, minute, second, millisecond * 1000, tzinfo=UTC)
    return int(moment.timestamp() * 1000)


def _slot_rows(date_str, n_slots, rate=0.0001):
    start = _ms(date_str)
    rows = []
    for i in range(n_slots):
        rows.append({"event_ms": start + i * 8 * 3600 * 1000, "rate": rate})
    return rows

def _slot_rows_bucket(bucket_start_ms, n_slots, rate=0.0001):
    rows = []
    for i in range(n_slots):
        rows.append({"event_ms": bucket_start_ms + i * 8 * 3600 * 1000, "rate": rate})
    return rows


def test_one_day_weekday_three_slots():
    rows = _slot_rows("2020-01-06", 3)
    df = aggregate_funding_to_nyse_buckets("BTC", ["2020-01-06"], rows)
    assert df["n_funding_slots"][0] == 3
    assert df["has_real_funding_8h"][0] is True
    assert df["funding_sum"][0] == pytest.approx(3 * 0.0001)
    assert df["funding_day_mean"][0] == pytest.approx(3 * 0.0001)


def test_one_day_weekday_two_slots():
    rows = _slot_rows("2020-01-06", 2)
    df = aggregate_funding_to_nyse_buckets("BTC", ["2020-01-06"], rows)
    assert df["has_real_funding_8h"][0] is True
    assert df["funding_sum"][0] == pytest.approx(2 * 0.0001)
    assert df["funding_day_mean"][0] == pytest.approx(2 * 0.0001)


def test_one_day_weekday_one_slot_null_mean():
    rows = _slot_rows("2020-01-06", 1)
    df = aggregate_funding_to_nyse_buckets("BTC", ["2020-01-06"], rows)
    assert df["has_real_funding_8h"][0] is False
    assert df["funding_sum"][0] == 0.0
    mean = df["funding_day_mean"][0]
    assert pl.Series([mean]).is_null()[0]
    assert not pl.Series([mean]).is_nan()[0]


def test_three_day_weekend_nine_slots():
    rows = _slot_rows_bucket(_ms("2020-01-02", 0, 0, 0, 0), 9)
    df = aggregate_funding_to_nyse_buckets("BTC", ["2020-01-01", "2020-01-04"], rows)
    # expected_days for 2020-01-04 = 3 (Jan 1 -> Jan 4)
    assert df["expected_days"][1] == 3
    assert df["n_funding_slots"][1] == 9
    assert df["has_real_funding_8h"][1] is True
    assert df["funding_sum"][1] == pytest.approx(9 * 0.0001)
    assert df["funding_day_mean"][1] == pytest.approx(9 * 0.0001 / 3)


def test_three_day_weekend_eight_slots():
    rows = _slot_rows_bucket(_ms("2020-01-02", 0, 0, 0, 0), 8)
    df = aggregate_funding_to_nyse_buckets("BTC", ["2020-01-01", "2020-01-04"], rows)
    assert df["has_real_funding_8h"][1] is True


def test_three_day_weekend_seven_slots():
    rows = _slot_rows_bucket(_ms("2020-01-02", 0, 0, 0, 0), 7)
    df = aggregate_funding_to_nyse_buckets("BTC", ["2020-01-01", "2020-01-04"], rows)
    assert df["has_real_funding_8h"][1] is False
    assert df["funding_sum"][1] == 0.0
    assert df["funding_day_mean"][1] is None


def test_four_day_holiday_twelve_slots():
    rows = _slot_rows_bucket(_ms("2020-01-02", 0, 0, 0, 0), 12)
    df = aggregate_funding_to_nyse_buckets("BTC", ["2020-01-01", "2020-01-05"], rows)
    assert df["expected_days"][1] == 4
    assert df["has_real_funding_8h"][1] is True
    assert df["funding_day_mean"][1] == pytest.approx(12 * 0.0001 / 4)


def test_four_day_holiday_eleven_slots():
    rows = _slot_rows_bucket(_ms("2020-01-02", 0, 0, 0, 0), 11)
    df = aggregate_funding_to_nyse_buckets("BTC", ["2020-01-01", "2020-01-05"], rows)
    assert df["has_real_funding_8h"][1] is True


def test_four_day_holiday_ten_slots():
    rows = _slot_rows_bucket(_ms("2020-01-02", 0, 0, 0, 0), 10)
    df = aggregate_funding_to_nyse_buckets("BTC", ["2020-01-01", "2020-01-05"], rows)
    assert df["has_real_funding_8h"][1] is False
    assert df["funding_sum"][1] == 0.0
    assert df["funding_day_mean"][1] is None


def test_duplicate_event_ms_same_rate_counts_once():
    rows = [
        {"event_ms": _ms("2020-01-06", 0), "rate": 0.0001},
        {"event_ms": _ms("2020-01-06", 0), "rate": 0.0001},
        {"event_ms": _ms("2020-01-06", 8), "rate": 0.0001},
    ]
    df = aggregate_funding_to_nyse_buckets("BTC", ["2020-01-06"], rows)
    assert df["n_funding_slots"][0] == 2
    assert df["funding_sum"][0] == pytest.approx(0.0002)


def test_duplicate_event_ms_conflicting_rate_raises():
    rows = [
        {"event_ms": _ms("2020-01-06", 0), "rate": 0.0001},
        {"event_ms": _ms("2020-01-06", 0), "rate": 0.0002},
    ]
    with pytest.raises(ValueError):
        aggregate_funding_to_nyse_buckets("BTC", ["2020-01-06"], rows)


def test_boundary_precision():
    rows = [
        {"event_ms": _ms("2020-01-03", 23, 59, 59, 999), "rate": 0.0001},
        {"event_ms": _ms("2020-01-03", 16, 0, 0, 0), "rate": 0.0001},
        {"event_ms": _ms("2020-01-04", 0, 0, 0, 0), "rate": 0.0002},
        {"event_ms": _ms("2020-01-04", 8, 0, 0, 0), "rate": 0.0002},
    ]
    df = aggregate_funding_to_nyse_buckets("BTC", ["2020-01-03", "2020-01-04"], rows)
    assert df["n_funding_slots"][0] == 2
    assert df["funding_sum"][0] == pytest.approx(0.0002)
    assert df["n_funding_slots"][1] == 2
    assert df["funding_sum"][1] == pytest.approx(0.0004)


# ---------------------------------------------------------------------------
# Static safety
# ---------------------------------------------------------------------------


def test_static_safety_no_candidate_d_reference():
    import inspect
    import ml_bot.candidate_f_funding as module
    source = inspect.getsource(module)
    assert "candidate_d" not in source
    assert "data/candidate_d" not in source
