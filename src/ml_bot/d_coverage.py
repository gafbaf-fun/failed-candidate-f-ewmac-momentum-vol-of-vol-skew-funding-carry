"""Offline 5-minute coverage checks for one UTC day of one Binance stream."""

from __future__ import annotations

from datetime import UTC, datetime

FIVE_MIN_MS = 300_000
EXPECTED = 288


def _day_start_ms(day: str) -> int:
    # day is YYYY-MM-DD (UTC)
    dt = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=UTC)
    return int(dt.timestamp() * 1000)


def _iso_utc(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def coverage(rows: list[dict], day: str) -> dict:
    """Return coverage stats for one UTC YYYY-MM-DD and one 5-minute stream.

    Each row is expected to have an integer `event_ms` UTC open/sample timestamp.
    """
    start_ms = _day_start_ms(day)
    end_ms = start_ms + EXPECTED * FIVE_MIN_MS  # exclusive

    seen: set[int] = set()
    observed = 0
    duplicates = 0
    invalid = 0

    for row in rows:
        event_ms = row.get("event_ms") if isinstance(row, dict) else None
        if not isinstance(event_ms, int) or isinstance(event_ms, bool):
            invalid += 1
            continue
        if event_ms < start_ms or event_ms >= end_ms:
            invalid += 1
            continue
        if (event_ms - start_ms) % FIVE_MIN_MS != 0:
            invalid += 1
            continue
        if event_ms in seen:
            duplicates += 1
        else:
            seen.add(event_ms)
            observed += 1

    missing = EXPECTED - observed
    first_gap = ""
    if missing:
        for i in range(EXPECTED):
            slot = start_ms + i * FIVE_MIN_MS
            if slot not in seen:
                first_gap = _iso_utc(slot)
                break

    return {
        "expected": EXPECTED,
        "observed": observed,
        "missing": missing,
        "duplicates": duplicates,
        "invalid": invalid,
        "first_gap": first_gap,
        "complete": missing == 0 and duplicates == 0 and invalid == 0,
    }
