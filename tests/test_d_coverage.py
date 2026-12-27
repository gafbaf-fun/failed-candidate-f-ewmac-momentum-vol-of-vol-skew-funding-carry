from datetime import UTC, datetime

from ml_bot.d_coverage import coverage

DAY = "2026-01-02"
START_MS = int(datetime(2026, 1, 2, tzinfo=UTC).timestamp() * 1000)
FIVE_MIN_MS = 300_000


def rows_for(slots):
    """Build rows from slot indices (0-based 5-minute slots within DAY)."""
    return [{"event_ms": START_MS + i * FIVE_MIN_MS} for i in slots]


def test_empty_stream():
    result = coverage([], DAY)
    assert result == {
        "expected": 288,
        "observed": 0,
        "missing": 288,
        "duplicates": 0,
        "invalid": 0,
        "first_gap": "2026-01-02T00:00:00Z",
        "complete": False,
    }


def test_complete_stream():
    rows = rows_for(range(288))
    result = coverage(rows, DAY)
    assert result == {
        "expected": 288,
        "observed": 288,
        "missing": 0,
        "duplicates": 0,
        "invalid": 0,
        "first_gap": "",
        "complete": True,
    }


def test_partial_stream_reports_first_gap():
    # Missing slot 0 (00:00) and slot 2 (00:10); has slot 1.
    rows = rows_for([1] + list(range(3, 288)))
    result = coverage(rows, DAY)
    assert result["expected"] == 288
    assert result["observed"] == 286
    assert result["missing"] == 2
    assert result["duplicates"] == 0
    assert result["invalid"] == 0
    assert result["first_gap"] == "2026-01-02T00:00:00Z"
    assert result["complete"] is False


def test_partial_stream_first_gap_midday():
    # Complete until 12:00:00Z (slot 144) missing, rest present.
    missing_slot = 144  # 12:00:00Z
    rows = rows_for([i for i in range(288) if i != missing_slot])
    result = coverage(rows, DAY)
    assert result["observed"] == 287
    assert result["missing"] == 1
    assert result["first_gap"] == "2026-01-02T12:00:00Z"
    assert result["complete"] is False


def test_corrupt_stream_counts_duplicates_offgrid_and_out_of_day():
    rows = rows_for(range(288))
    # Add a duplicate of a valid slot
    rows.append({"event_ms": START_MS + 10 * FIVE_MIN_MS})
    # Add off-grid timestamp (inside day but not on 5-min boundary)
    rows.append({"event_ms": START_MS + 61_000})
    # Add out-of-day timestamp (next day, on grid)
    rows.append({"event_ms": START_MS + 288 * FIVE_MIN_MS})
    # Add out-of-day timestamp (previous day)
    rows.append({"event_ms": START_MS - FIVE_MIN_MS})
    # Add malformed rows
    rows.append({"event_ms": "not-an-int"})
    rows.append({"event_ms": None})
    rows.append({})
    rows.append("bad")  # not a dict

    result = coverage(rows, DAY)
    assert result["expected"] == 288
    assert result["observed"] == 288
    assert result["missing"] == 0
    assert result["duplicates"] == 1
    assert result["invalid"] == 7
    assert result["first_gap"] == ""
    assert result["complete"] is False


def test_duplicate_only_does_not_inflate_observed():
    rows = rows_for([0, 0, 0])
    result = coverage(rows, DAY)
    assert result["observed"] == 1
    assert result["duplicates"] == 2
    assert result["missing"] == 287
    assert result["first_gap"] == "2026-01-02T00:05:00Z"
    assert result["complete"] is False


def test_invalid_bool_not_treated_as_int():
    # bool is a subclass of int in Python; should be rejected as invalid.
    rows = rows_for(range(1, 288))
    rows.append({"event_ms": True})
    result = coverage(rows, DAY)
    assert result["observed"] == 287
    assert result["invalid"] == 1
    assert result["missing"] == 1
