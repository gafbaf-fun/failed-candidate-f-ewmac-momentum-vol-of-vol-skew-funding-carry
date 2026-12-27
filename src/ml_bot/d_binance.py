"""Offline parsing of Binance public daily zipped CSV payloads."""

from __future__ import annotations

import csv
import io
import math
import re
import zipfile
from datetime import UTC, datetime

FIVE_MIN_MS = 300_000
DAY_MS = 86_400_000
_US_THRESHOLD = 10 ** 15

KINDS = ("spot", "perp", "metrics")

_INT_RE = re.compile(r"^[+-]?\d+$")
_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Header column names (in lookup order) for each required output field.
_CANDLE_COLUMNS = (
    ("open_time", ("open_time", "time", "openTime", "open_time_utc")),
    ("open", ("open",)),
    ("high", ("high",)),
    ("low", ("low",)),
    ("close", ("close",)),
    ("volume", ("volume",)),
    ("taker_buy", ("taker_buy_volume", "taker_buy", "takerBuyVolume")),
)
_METRIC_COLUMNS = (
    ("create_time", ("create_time", "time")),
    ("symbol", ("symbol",)),
    ("oi", ("sum_open_interest", "oi", "open_interest")),
)

# Positional (headerless) layouts.
def _positional_columns(kind: str) -> dict[str, int]:
    if kind == "metrics":
        return {"create_time": 0, "symbol": 1, "oi": 2}
    return {"open_time": 0, "open": 1, "high": 2, "low": 3, "close": 4, "volume": 5, "taker_buy": 9}

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def parse_zip(payload: bytes, kind: str, symbol: str, day: str) -> list[dict]:
    """Parse one day of Binance public daily data from a zipped CSV payload.

    ``kind`` is ``"spot"`` or ``"perp"`` for 5m klines or ``"metrics"``
    for futures metrics.  Timestamps may be epoch milliseconds or
    microseconds; kline ``open_time`` values in microseconds are
    normalized to milliseconds.  The CSV inside the zip may carry a
    header or not.  Gaps and unsorted source rows are allowed; output
    rows are sorted by ``event_ms``.
    """
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("payload must be bytes")
    if not isinstance(kind, str):
        raise TypeError("kind must be a str")
    if not isinstance(symbol, str):
        raise TypeError("symbol must be a str")
    if not isinstance(day, str):
        raise TypeError("day must be a str")
    if kind not in KINDS:
        raise ValueError(f"unknown kind: {kind!r}")
    start_ms = _day_start_ms(day)

    rows = _csv_rows(_read_zip_csv(payload))
    if not rows:
        raise ValueError("payload contains no rows")

    close_idx = None
    if _looks_like_header(kind, rows[0]):
        header = rows[0]
        data_rows = rows[1:]
        columns = _map_columns_by_name(kind, header)
        width = len(header)
        if "close_time" in header:
            close_idx = header.index("close_time")
    else:
        data_rows = rows
        columns = _positional_columns(kind)
        width = len(data_rows[0])
        close_idx = 6
        for canonical, index in columns.items():
            if index >= width:
                raise ValueError(f"row is too short for column {canonical}")

    if not data_rows:
        raise ValueError("payload contains no data rows")

    result: list[dict] = []
    seen: set[int] = set()
    for position, row in enumerate(data_rows, start=1):
        if len(row) != width:
            raise ValueError(f"row {position} has {len(row)} columns, expected {width}")
        if kind in ("spot", "perp"):
            event_ms = _timestamp_to_ms(row[columns["open_time"]], f"row {position} open_time")
            _check_event(event_ms, start_ms, day)
            if event_ms in seen:
                raise ValueError(f"duplicate event_ms {event_ms}")
            seen.add(event_ms)
            if close_idx is not None:
                scale = 1000 if int(row[columns["open_time"]]) >= _US_THRESHOLD else 1
                if int(row[close_idx]) != (event_ms + FIVE_MIN_MS) * scale - 1:
                    raise ValueError("unexpected candle duration")
            result.append({
                "event_ms": event_ms,
                "end_ms": event_ms + FIVE_MIN_MS,
                "open": _number(row[columns["open"]], f"row {position} open"),
                "high": _number(row[columns["high"]], f"row {position} high"),
                "low": _number(row[columns["low"]], f"row {position} low"),
                "close": _number(row[columns["close"]], f"row {position} close"),
                "volume": _number(row[columns["volume"]], f"row {position} volume"),
                "taker_buy": _number(row[columns["taker_buy"]], f"row {position} taker_buy"),
            })
        else:
            event_ms = _parse_create_time(row[columns["create_time"]], f"row {position} create_time")
            _check_event(event_ms, start_ms, day)
            if event_ms in seen:
                raise ValueError(f"duplicate event_ms {event_ms}")
            seen.add(event_ms)
            row_symbol = row[columns["symbol"]].strip()
            if row_symbol != symbol:
                raise ValueError(f"symbol mismatch: {row_symbol!r} != {symbol!r}")
            result.append({
                "event_ms": event_ms,
                "end_ms": event_ms,
                "oi": _number(row[columns["oi"]], f"row {position} sum_open_interest"),
            })

    result.sort(key=lambda item: item["event_ms"])
    return result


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


def _looks_like_header(kind: str, first: list[str]) -> bool:
    cell = first[0].strip() if first else ""
    if kind in ("spot", "perp"):
        try:
            int(cell)
        except ValueError:
            return True
        return False
    try:
        _parse_create_time(cell)
    except ValueError:
        return True
    return False


def _map_columns_by_name(kind: str, header: list[str]) -> dict[str, int]:
    names = [cell.strip() for cell in header]
    table = _CANDLE_COLUMNS if kind in ("spot", "perp") else _METRIC_COLUMNS
    columns: dict[str, int] = {}
    for canonical, aliases in table:
        for alias in aliases:
            if alias in names:
                columns[canonical] = names.index(alias)
                break
        else:
            raise ValueError(f"missing required column for {kind}: {canonical}")
    return columns


def _day_start_ms(day: str) -> int:
    if not _DAY_RE.match(day):
        raise ValueError(f"day must be YYYY-MM-DD: {day!r}")
    try:
        parsed = datetime.strptime(day, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"day is not a valid date: {day!r}") from exc
    return _utc_to_ms(parsed.replace(tzinfo=UTC))


def _check_event(event_ms: int, start_ms: int, day: str) -> None:
    offset = event_ms - start_ms
    if not 0 <= offset < DAY_MS:
        raise ValueError(f"event_ms {event_ms} is outside day {day}")
    if offset % FIVE_MIN_MS:
        raise ValueError(f"event_ms {event_ms} is off the {FIVE_MIN_MS}ms cadence grid")


def _timestamp_to_ms(cell: str, what: str) -> int:
    text = cell.strip()
    if not _INT_RE.match(text):
        raise ValueError(f"{what} is not an integer timestamp: {cell!r}")
    value = int(text)
    if value >= _US_THRESHOLD:
        if value % 1000:
            raise ValueError("sub-millisecond open time")
        value //= 1000
    return value


def _parse_create_time(cell: str, what: str = "create_time") -> int:
    text = cell.strip()
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        try:
            parsed = datetime.strptime(text, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            raise ValueError(f"{what} is not a UTC timestamp: {cell!r}") from None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return _utc_to_ms(parsed.astimezone(UTC))


def _number(cell: str, what: str) -> float:
    text = cell.strip()
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{what} is not numeric: {cell!r}") from None
    if not math.isfinite(value):
        raise ValueError(f"{what} is not finite: {cell!r}")
    return value


def _utc_to_ms(moment: datetime) -> int:
    delta = moment - _EPOCH
    return delta.days * DAY_MS + delta.seconds * 1000 + delta.microseconds // 1000
