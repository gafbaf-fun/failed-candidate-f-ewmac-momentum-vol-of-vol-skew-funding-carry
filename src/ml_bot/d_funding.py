"""Offline parsing of Binance monthly funding-rate zipped CSV payloads."""

from __future__ import annotations

import csv
import io
import math
import re
import zipfile
from datetime import UTC, datetime

_INT_RE = re.compile(r"^[+-]?\d+$")
_MONTH_RE = re.compile(r"^\d{4}-\d{2}$")
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_DAY_MS = 86_400_000
_EIGHT_HOURS_MS = 8 * 3_600_000
_JITTER_LIMIT_MS = 60_000

_COLUMNS = ("calc_time", "funding_interval_hours", "last_funding_rate")


def parse_funding(payload: bytes, month: str) -> list[dict]:
    """Parse one month of Binance funding data from a zipped CSV payload.

    The CSV inside the zip may carry the header
    ``calc_time,funding_interval_hours,last_funding_rate`` or be headerless.
    ``month`` is ``YYYY-MM``.  ``event_ms`` and ``end_ms`` are the exact
    ``calc_time`` milliseconds (jitter preserved).  ``interval_hours`` is a
    positive int and ``rate`` is a signed finite float.  Rows are sorted by
    ``event_ms``.  Duplicates, invalid data, and out-of-month rows are
    rejected.
    """
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("payload must be bytes")
    if not isinstance(month, str):
        raise TypeError("month must be a str")

    start_ms, end_ms = _month_bounds(month)
    rows = _csv_rows(_read_zip_csv(payload))
    if not rows:
        raise ValueError("payload contains no rows")

    if _looks_like_header(rows[0]):
        header = [cell.strip() for cell in rows[0]]
        columns = _map_columns_by_name(header)
        data_rows = rows[1:]
        width = len(header)
    else:
        data_rows = rows
        columns = {name: index for index, name in enumerate(_COLUMNS)}
        width = len(_COLUMNS)
        for canonical, index in columns.items():
            if index >= len(data_rows[0]):
                raise ValueError(f"row is too short for column {canonical}")

    if not data_rows:
        raise ValueError("payload contains no data rows")

    result: list[dict] = []
    seen: set[int] = set()
    for position, row in enumerate(data_rows, start=1):
        if len(row) != width:
            raise ValueError(f"row {position} has {len(row)} columns, expected {width}")

        event_ms = _parse_int(row[columns["calc_time"]], f"row {position} calc_time")
        if event_ms < start_ms or event_ms >= end_ms:
            raise ValueError(f"row {position} calc_time {event_ms} is outside month {month}")
        if event_ms in seen:
            raise ValueError(f"duplicate calc_time {event_ms}")
        seen.add(event_ms)

        interval_hours = _parse_int(
            row[columns["funding_interval_hours"]],
            f"row {position} funding_interval_hours",
        )
        if interval_hours <= 0:
            raise ValueError(f"row {position} funding_interval_hours must be positive: {row[columns['funding_interval_hours']]!r}")

        rate = _number(row[columns["last_funding_rate"]], f"row {position} last_funding_rate")

        result.append({
            "event_ms": event_ms,
            "end_ms": event_ms,
            "interval_hours": interval_hours,
            "rate": rate,
        })

    result.sort(key=lambda item: item["event_ms"])
    return result


def funding_coverage(rows: list[dict], month: str) -> dict:
    """Return coverage stats for one month of fixed 8-hour UTC funding slots.

    Expected slots are the 00:00:00, 08:00:00, and 16:00:00 UTC slots for each
    day in ``month``.  A row is observed when its ``event_ms`` falls within
    0-59999ms after a slot and its ``interval_hours`` is 8.  Rows with other
    intervals or off-grid timestamps are invalid.
    """
    if not isinstance(month, str):
        raise TypeError("month must be a str")

    start_ms, end_ms = _month_bounds(month)
    expected_slots = _expected_slots(start_ms, end_ms)
    expected = len(expected_slots)
    valid_slots = set(expected_slots)

    seen: set[int] = set()
    observed = 0
    duplicates = 0
    invalid = 0

    for row in rows:
        if not isinstance(row, dict):
            invalid += 1
            continue

        event_ms = row.get("event_ms")
        interval_hours = row.get("interval_hours")

        if not _is_int_value(event_ms):
            invalid += 1
            continue
        if not _is_int_value(interval_hours):
            invalid += 1
            continue
        if interval_hours != 8:
            invalid += 1
            continue
        if event_ms < start_ms or event_ms >= end_ms:
            invalid += 1
            continue

        slot = _slot_for_event(event_ms, start_ms)
        if slot is None or slot not in valid_slots:
            invalid += 1
            continue

        if slot in seen:
            duplicates += 1
        else:
            seen.add(slot)
            observed += 1

    missing = expected - observed
    return {
        "expected": expected,
        "observed": observed,
        "missing": missing,
        "duplicates": duplicates,
        "invalid": invalid,
        "complete": missing == 0 and duplicates == 0 and invalid == 0,
    }


def _read_zip_csv(payload: bytes) -> str:
    try:
        archive = zipfile.ZipFile(io.BytesIO(bytes(payload)))
    except zipfile.BadZipFile as exc:
        raise ValueError("payload is not a zip archive") from exc
    with archive:
        names = archive.namelist()
        files = [name for name in names if not name.endswith("/")]
        csv_names = [name for name in files if name.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("payload contains no CSV")
        if len(csv_names) != 1:
            raise ValueError("ambiguous CSV archive")
        name = csv_names[0]
        data = archive.read(name)
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV payload is not valid UTF-8") from exc


def _csv_rows(text: str) -> list[list[str]]:
    return [row for row in csv.reader(io.StringIO(text)) if any(cell.strip() for cell in row)]


def _looks_like_header(first: list[str]) -> bool:
    cell = first[0].strip() if first else ""
    if not cell:
        return True
    try:
        _parse_int(cell, "calc_time")
    except ValueError:
        return True
    return False


def _map_columns_by_name(header: list[str]) -> dict[str, int]:
    columns: dict[str, int] = {}
    for canonical in _COLUMNS:
        if canonical in header:
            columns[canonical] = header.index(canonical)
        else:
            raise ValueError(f"missing required column: {canonical}")
    return columns


def _month_bounds(month: str) -> tuple[int, int]:
    if not _MONTH_RE.match(month):
        raise ValueError(f"month must be YYYY-MM: {month!r}")
    year = int(month[:4])
    month_num = int(month[5:7])
    if not 1 <= month_num <= 12:
        raise ValueError(f"month must be YYYY-MM: {month!r}")
    start = datetime(year, month_num, 1, tzinfo=UTC)
    if month_num == 12:
        end = datetime(year + 1, 1, 1, tzinfo=UTC)
    else:
        end = datetime(year, month_num + 1, 1, tzinfo=UTC)
    return _utc_to_ms(start), _utc_to_ms(end)


def _expected_slots(start_ms: int, end_ms: int) -> list[int]:
    slots: list[int] = []
    day_start = start_ms
    while day_start < end_ms:
        for offset in (0, _EIGHT_HOURS_MS, 2 * _EIGHT_HOURS_MS):
            slot = day_start + offset
            if slot < end_ms:
                slots.append(slot)
        day_start += _DAY_MS
    return slots


def _slot_for_event(event_ms: int, month_start_ms: int) -> int | None:
    offset = event_ms - month_start_ms
    if offset < 0:
        return None
    slot_index = offset // _EIGHT_HOURS_MS
    slot = month_start_ms + slot_index * _EIGHT_HOURS_MS
    jitter = event_ms - slot
    if 0 <= jitter < _JITTER_LIMIT_MS:
        return slot
    return None


def _parse_int(cell: str, what: str) -> int:
    text = cell.strip()
    if not _INT_RE.match(text):
        raise ValueError(f"{what} is not an integer: {cell!r}")
    return int(text)


def _number(cell: str, what: str) -> float:
    text = cell.strip()
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{what} is not numeric: {cell!r}") from None
    if not math.isfinite(value):
        raise ValueError(f"{what} is not finite: {cell!r}")
    return value


def _is_int_value(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _utc_to_ms(moment: datetime) -> int:
    delta = moment - _EPOCH
    return delta.days * _DAY_MS + delta.seconds * 1000 + delta.microseconds // 1000
