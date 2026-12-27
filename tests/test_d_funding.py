"""Offline tests for the Binance monthly funding-rate parser and coverage."""

import io
import zipfile
from datetime import UTC, datetime

import pytest

from ml_bot.d_funding import funding_coverage, parse_funding

MONTH = "2026-11"
HEADER = "calc_time,funding_interval_hours,last_funding_rate"
MONTH_START = int(datetime(2026, 11, 1, tzinfo=UTC).timestamp() * 1000)
HOUR_MS = 3_600_000
EIGHT_HOURS_MS = 8 * HOUR_MS


def _zip_bytes(csv_text, name="data.csv"):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr(name, csv_text)
    return stream.getvalue()


def _month_start(month):
    year, month_num = map(int, month.split("-"))
    return int(datetime(year, month_num, 1, tzinfo=UTC).timestamp() * 1000)


def _next_month_start(month):
    year, month_num = map(int, month.split("-"))
    if month_num == 12:
        return int(datetime(year + 1, 1, 1, tzinfo=UTC).timestamp() * 1000)
    return int(datetime(year, month_num + 1, 1, tzinfo=UTC).timestamp() * 1000)


def _expected_slots(month):
    return list(range(_month_start(month), _next_month_start(month), EIGHT_HOURS_MS))


def _rows_for_slots(month, jitter=0, interval_hours=8, rate=0.0001):
    rows = []
    for slot in _expected_slots(month):
        rows.append({
            "event_ms": slot + jitter,
            "end_ms": slot + jitter,
            "interval_hours": interval_hours,
            "rate": rate,
        })
    return rows


def test_parse_example_header_and_jitter_preserved():
    payload = _zip_bytes(f"{HEADER}\n1793520000003,8,0.00010000\n")
    rows = parse_funding(payload, MONTH)
    assert rows == [
        {
            "event_ms": 1793520000003,
            "end_ms": 1793520000003,
            "interval_hours": 8,
            "rate": 0.0001,
        }
    ]


def test_parse_headerless_sorted_and_preserves_exact_ms():
    # Unsorted, with jitter preserved and negative rate.
    second = MONTH_START + EIGHT_HOURS_MS + 17
    first = MONTH_START + 3
    payload = _zip_bytes(f"{second},8,-0.00030000\n{first},8,0.00010000\n")
    rows = parse_funding(payload, MONTH)
    assert [row["event_ms"] for row in rows] == [first, second]
    assert [row["end_ms"] for row in rows] == [first, second]
    assert rows[0]["interval_hours"] == 8
    assert isinstance(rows[0]["interval_hours"], int)
    assert rows[1]["rate"] == pytest.approx(-0.0003)
    assert isinstance(rows[1]["rate"], float)


def test_parse_accepts_named_header_extra_columns():
    csv_text = (
        "last_funding_rate,calc_time,funding_interval_hours,ignored\n"
        "0.00010000,1793520000003,8,x\n"
    )
    rows = parse_funding(_zip_bytes(csv_text), MONTH)
    assert rows[0]["event_ms"] == 1793520000003
    assert rows[0]["rate"] == pytest.approx(0.0001)


def test_parse_rejects_non_bytes_payload():
    with pytest.raises(TypeError, match="bytes"):
        parse_funding("not-bytes", MONTH)  # type: ignore[arg-type]


def test_parse_rejects_bad_month_format():
    payload = _zip_bytes(f"{HEADER}\n1793520000003,8,0.00010000\n")
    for bad in ("2026/11", "2026-1", "26-11", "2026-13", "202611", ""):
        with pytest.raises(ValueError, match="month"):
            parse_funding(payload, bad)


def test_parse_rejects_non_zip():
    with pytest.raises(ValueError):
        parse_funding(b"not a zip", MONTH)


def test_parse_rejects_missing_column():
    payload = _zip_bytes("calc_time,last_funding_rate\n1793520000003,0.0001\n")
    with pytest.raises(ValueError, match="funding_interval_hours"):
        parse_funding(payload, MONTH)


def test_parse_rejects_row_wrong_column_count():
    payload = _zip_bytes(f"{HEADER}\n1793520000003,8\n")
    with pytest.raises(ValueError, match="columns"):
        parse_funding(payload, MONTH)


def test_parse_rejects_duplicates():
    payload = _zip_bytes(
        f"{HEADER}\n1793520000003,8,0.00010000\n1793520000003,8,0.00020000\n"
    )
    with pytest.raises(ValueError, match="duplicate"):
        parse_funding(payload, MONTH)


def test_parse_rejects_out_of_month():
    before = MONTH_START - 1
    after = _next_month_start(MONTH)
    for ts in (before, after):
        payload = _zip_bytes(f"{HEADER}\n{ts},8,0.00010000\n")
        with pytest.raises(ValueError, match="outside month"):
            parse_funding(payload, MONTH)


def test_parse_rejects_invalid_calc_time():
    for bad in ("abc", "1.0", "", "1793520000003.0"):
        payload = _zip_bytes(f"{HEADER}\n{bad},8,0.00010000\n")
        with pytest.raises(ValueError, match="calc_time"):
            parse_funding(payload, MONTH)


def test_parse_rejects_invalid_interval_hours():
    for bad in ("0", "-8", "8.0", "abc", ""):
        payload = _zip_bytes(f"{HEADER}\n1793520000003,{bad},0.00010000\n")
        with pytest.raises(ValueError):
            parse_funding(payload, MONTH)


def test_parse_rejects_invalid_rate():
    for bad in ("nan", "inf", "-inf", "abc", ""):
        payload = _zip_bytes(f"{HEADER}\n1793520000003,8,{bad}\n")
        with pytest.raises(ValueError):
            parse_funding(payload, MONTH)


def test_parse_rejects_empty_payload_rows():
    payload = _zip_bytes(HEADER + "\n")
    with pytest.raises(ValueError, match="no data rows"):
        parse_funding(payload, MONTH)


def test_coverage_complete_with_jitter():
    rows = _rows_for_slots(MONTH, jitter=59_999)
    result = funding_coverage(rows, MONTH)
    assert result == {
        "expected": 90,
        "observed": 90,
        "missing": 0,
        "duplicates": 0,
        "invalid": 0,
        "complete": True,
    }


def test_coverage_gaps_jitter_and_negatives():
    slots = _expected_slots(MONTH)
    # Keep most slots, drop two to create gaps, add jitter and negative rates.
    rows = []
    for i, slot in enumerate(slots):
        if i in (5, 42):
            continue
        jitter = 3 if i % 2 == 0 else 59_999
        rate = -0.00025 if i % 3 == 0 else 0.0001
        rows.append(
            {
                "event_ms": slot + jitter,
                "end_ms": slot + jitter,
                "interval_hours": 8,
                "rate": rate,
            }
        )
    result = funding_coverage(rows, MONTH)
    assert result["expected"] == 90
    assert result["observed"] == 88
    assert result["missing"] == 2
    assert result["duplicates"] == 0
    assert result["invalid"] == 0
    assert result["complete"] is False


def test_coverage_flags_duplicates_offgrid_other_intervals_and_out_of_month():
    slots = _expected_slots(MONTH)
    rows = _rows_for_slots(MONTH, jitter=0)
    # Duplicate of a valid slot (within jitter window).
    rows.append({"event_ms": slots[0] + 10, "end_ms": slots[0] + 10, "interval_hours": 8, "rate": 0.0001})
    # Off-grid but in month (1 hour after slot).
    rows.append({"event_ms": slots[1] + HOUR_MS, "end_ms": slots[1] + HOUR_MS, "interval_hours": 8, "rate": 0.0001})
    # Wrong interval (not 8 hours).
    rows.append({"event_ms": slots[2], "end_ms": slots[2], "interval_hours": 4, "rate": 0.0001})
    # Out of month.
    rows.append({"event_ms": _next_month_start(MONTH), "end_ms": _next_month_start(MONTH), "interval_hours": 8, "rate": 0.0001})
    # Jitter boundary too late (60000ms is not allowed).
    rows.append({"event_ms": slots[3] + 60_000, "end_ms": slots[3] + 60_000, "interval_hours": 8, "rate": 0.0001})
    # Malformed rows.
    rows.append({"event_ms": "bad", "interval_hours": 8})
    rows.append({"event_ms": slots[4], "interval_hours": True})
    rows.append("bad")  # type: ignore[list-item]

    result = funding_coverage(rows, MONTH)
    assert result["expected"] == 90
    assert result["observed"] == 90
    assert result["missing"] == 0
    assert result["duplicates"] == 1
    assert result["invalid"] == 7
    assert result["complete"] is False


def test_coverage_empty_month():
    result = funding_coverage([], MONTH)
    assert result == {
        "expected": 90,
        "observed": 0,
        "missing": 90,
        "duplicates": 0,
        "invalid": 0,
        "complete": False,
    }


def test_coverage_month_boundaries_and_expected_count():
    # February 2024 is a leap month => 29 days * 3 = 87 slots.
    feb_rows = _rows_for_slots("2024-02")
    result = funding_coverage(feb_rows, "2024-02")
    assert result["expected"] == 87
    assert result["complete"] is True


def test_coverage_rejects_bad_month():
    with pytest.raises(ValueError, match="month"):
        funding_coverage([], "2026-13")


def test_parse_rejects_month_type():
    payload = _zip_bytes(f"{HEADER}\n1793520000003,8,0.00010000\n")
    with pytest.raises(TypeError, match="month"):
        parse_funding(payload, 202611)  # type: ignore[arg-type]
