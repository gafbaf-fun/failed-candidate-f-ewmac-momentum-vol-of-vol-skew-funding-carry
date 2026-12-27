"""Candidate F: Binance USD-M 8h funding loader & NYSE bucket aggregator.

Development-only module. Strict holdout firewall: months strictly before
2024-01 (closed UTC months). Never touches the candidate D archive.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

import polars as pl
import requests

from .d_funding import parse_funding, funding_coverage
from .d_settlements import download_funding

CRYPTO_FUNDING_SYMBOLS: dict[str, str] = {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "SOL": "SOLUSDT"}
BINANCE_FUNDING_LISTING_START_MONTH: dict[str, str] = {
    "BTCUSDT": "2019-09",
    "ETHUSDT": "2019-11",
    "SOLUSDT": "2020-09",
}
MAX_DEV_MONTH: str = "2023-12"
_HOLDOUT_CUTOFF_MS: int = int(datetime(2024, 1, 1, tzinfo=UTC).timestamp() * 1000)
DEFAULT_FUNDING_CACHE_DIR: Path = Path(__file__).resolve().parents[2] / "data" / "candidate_f" / "funding"

FUNDING_BUCKET_SCHEMA: dict[str, pl.DataType] = {"symbol": pl.Utf8, "date": pl.Utf8, "expected_days": pl.Int64, "n_funding_slots": pl.Int64, "has_real_funding_8h": pl.Boolean, "funding_sum": pl.Float64, "raw_funding_sum": pl.Float64, "funding_day_mean": pl.Float64}

_DAY_MS = 86_400_000
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_EIGHT_HOURS_MS = 8 * 3_600_000


def _utc_to_ms(moment: datetime) -> int:
    delta = moment - _EPOCH
    return delta.days * _DAY_MS + delta.seconds * 1000 + delta.microseconds // 1000


def _end_of_day_ms(date_str: str) -> int:
    year, month_num, day = map(int, date_str.split("-"))
    moment = datetime(year, month_num, day, 23, 59, 59, 999000, tzinfo=UTC)
    return _utc_to_ms(moment)


def _start_of_day_ms(date_str: str) -> int:
    year, month_num, day = map(int, date_str.split("-"))
    moment = datetime(year, month_num, day, 0, 0, 0, 0, tzinfo=UTC)
    return _utc_to_ms(moment)


def _month_bounds_ms(month: str) -> tuple[int, int]:
    """Return [YYYY-MM-01T00:00:00Z, next-month-01T00:00:00Z) in epoch ms."""
    year, month_num = map(int, month.split("-"))
    start_moment = datetime(year, month_num, 1, tzinfo=UTC)
    if month_num == 12:
        next_moment = datetime(year + 1, 1, 1, tzinfo=UTC)
    else:
        next_moment = datetime(year, month_num + 1, 1, tzinfo=UTC)
    return _utc_to_ms(start_moment), _utc_to_ms(next_moment)


def _validate_nyse_dates(nyse_dates: list[str], allow_eval: bool = False) -> None:
    """Validate canonical ISO YYYY-MM-DD NYSE session dates, ascending and pre-holdout."""
    if not isinstance(nyse_dates, list) or any(not isinstance(d, str) for d in nyse_dates):
        raise ValueError("nyse_dates must be a list of strings")

    for d in nyse_dates:
        try:
            parsed = datetime.strptime(d, "%Y-%m-%d")
        except ValueError:
            raise ValueError(f"invalid ISO date: {d!r}") from None
        if parsed.strftime("%Y-%m-%d") != d:
            raise ValueError(f"invalid ISO date: {d!r}")

    if len(nyse_dates) > 1:
        for a, b in zip(nyse_dates, nyse_dates[1:]):
            if a >= b:
                raise ValueError("nyse_dates must be strictly ascending")

    if not allow_eval and nyse_dates and nyse_dates[-1] >= "2024-01-01":
        raise ValueError(f"nyse_dates contains eval-period date {nyse_dates[-1]!r} without allow_eval")


def validate_funding_month_range(start_month: str, end_month: str | None, allow_eval: bool = False) -> list[str]:
    """Validate and enumerate closed UTC months strictly before 2024-01."""
    if not isinstance(start_month, str) or not isinstance(end_month, str):
        raise ValueError("start_month and end_month must be strings")

    def _validate_month(month: str) -> str:
        try:
            parsed = datetime.strptime(month, "%Y-%m")
        except ValueError:
            raise ValueError(f"invalid month format: {month!r}") from None
        if parsed.strftime("%Y-%m") != month:
            raise ValueError(f"invalid month format: {month!r}")
        return month

    start_month = _validate_month(start_month)
    if end_month is None:
        raise ValueError("end_month is required")
    end_month = _validate_month(end_month)

    current_month = datetime.now(UTC).strftime("%Y-%m")
    if start_month < current_month:
        pass
    else:
        raise ValueError(f"month {start_month} is not a closed UTC month")
    if end_month < current_month:
        pass
    else:
        raise ValueError(f"month {end_month} is not a closed UTC month")

    if start_month > end_month:
        raise ValueError(f"start_month {start_month} is after end_month {end_month}")

    if not allow_eval and end_month > MAX_DEV_MONTH:
        raise ValueError(f"end_month {end_month} is past the dev holdout firewall ({MAX_DEV_MONTH})")

    months = []
    year, month_num = map(int, start_month.split("-"))
    while (year * 12 + month_num) <= (int(end_month[:4]) * 12 + int(end_month[5:])):
        months.append(f"{year:04d}-{month_num:02d}")
        month_num += 1
        if month_num > 12:
            month_num = 1
            year += 1
    return months


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_symbol_funding_month(
    symbol: str,
    month: str,
    cache_dir: Path,
    session: Any | None = None,
    fetcher: Callable[[Any, str, str], tuple[bytes, int, str]] | None = None,
    allow_eval: bool = False,
    respect_listing_months: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch, parse, cache and checksum one month of funding for one symbol."""
    validate_funding_month_range(month, month, allow_eval=allow_eval)

    if symbol not in CRYPTO_FUNDING_SYMBOLS:
        raise ValueError(f"unknown crypto funding symbol: {symbol!r}")
    binance_symbol = CRYPTO_FUNDING_SYMBOLS[symbol]

    folder = Path(cache_dir) / binance_symbol / month
    unpublished_path = folder / "unpublished.json"

    listing_start = BINANCE_FUNDING_LISTING_START_MONTH.get(binance_symbol)
    if respect_listing_months and listing_start is not None and month < listing_start:
        if unpublished_path.exists():
            meta = json.loads(unpublished_path.read_text())
            if meta.get("month") != month or meta.get("symbol") != binance_symbol:
                raise ValueError("cached unpublished.json metadata mismatch")
            return [], meta
        folder.mkdir(parents=True, exist_ok=True)
        meta = {
            "symbol": binance_symbol,
            "month": month,
            "status": "pre_listing",
            "reason": f"pre_listing (contract listed {listing_start})",
        }
        unpublished_path.write_text(json.dumps(meta, indent=2))
        return [], meta

    folder.mkdir(parents=True, exist_ok=True)

    if unpublished_path.exists():
        meta = json.loads(unpublished_path.read_text())
        if meta.get("month") != month or meta.get("symbol") != binance_symbol:
            raise ValueError("cached unpublished.json metadata mismatch")
        return [], meta

    rows_path = folder / "rows.parquet"
    raw_path = folder / "raw.zip"
    meta_path = folder / "meta.json"
    if rows_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("month") != month or meta.get("binance_symbol") != binance_symbol:
            raise ValueError("cached meta.json symbol/month mismatch")
        if meta.get("raw_sha256"):
            if not raw_path.exists():
                raise ValueError("cached raw.zip missing")
            if _sha256_file(raw_path) != meta["raw_sha256"]:
                raise ValueError("raw.zip checksum mismatch")
        if meta.get("parquet_sha256"):
            if _sha256_file(rows_path) != meta["parquet_sha256"]:
                raise ValueError("rows.parquet checksum mismatch")
        import pyarrow as pa
        import pyarrow.parquet as pq
        data = rows_path.read_bytes()
        rows = pq.ParquetFile(pa.BufferReader(data)).read(use_threads=False).to_pylist()
        start_ms, end_ms = _month_bounds_ms(month)
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("cached funding row must be a dict")
            event_ms = row.get("event_ms")
            if isinstance(event_ms, bool) or not isinstance(event_ms, int):
                raise ValueError(f"cached funding row has invalid event_ms: {event_ms!r}")
            if not (start_ms <= event_ms < end_ms):
                raise ValueError(f"cached funding row event_ms {event_ms} out of bounds for month {month}")
            if not allow_eval and event_ms >= _HOLDOUT_CUTOFF_MS:
                raise ValueError(f"cached funding row event_ms {event_ms} crosses holdout cutoff")
            rate = row.get("rate")
            if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate):
                raise ValueError(f"cached funding row has invalid rate: {rate!r}")
        return rows, meta

    owns_session = False
    try:
        if fetcher is not None:
            raw, received_ms, source_url = fetcher(session, binance_symbol, month)
        else:
            if session is None:
                session = requests.Session()
                owns_session = True
            raw, received_ms, source_url = download_funding(session, binance_symbol, month)
        rows = parse_funding(raw, month)
        coverage = funding_coverage(rows, month)
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            meta = {
                "symbol": binance_symbol,
                "month": month,
                "status": "unpublished",
                "reason": str(exc),
            }
            unpublished_path.write_text(json.dumps(meta, indent=2))
            return [], meta
        if exc.response is not None and exc.response.status_code == 403:
            raw_body = getattr(exc.response, "text", None)
            body = ""
            if isinstance(raw_body, str):
                body = raw_body
            elif isinstance(raw_body, (bytes, bytearray)):
                body = raw_body.decode("utf-8", errors="ignore")
            else:
                raw_content = getattr(exc.response, "content", None)
                if isinstance(raw_content, (bytes, bytearray)):
                    body = raw_content.decode("utf-8", errors="ignore")
                elif isinstance(raw_content, str):
                    body = raw_content
            if "AccessDenied" in body:
                raise
            m = re.search(r"<Code>\s*([^<\s]+)\s*</Code>", body)
            if (m is not None and m.group(1) == "NoSuchKey") or (m is None and body.strip() == "NoSuchKey"):
                meta = {
                    "symbol": binance_symbol,
                    "month": month,
                    "status": "unpublished",
                    "reason": f"403 NoSuchKey: {exc}",
                }
                unpublished_path.write_text(json.dumps(meta, indent=2))
                return [], meta
        raise
    except FileNotFoundError as exc:
        meta = {
            "symbol": binance_symbol,
            "month": month,
            "status": "unpublished",
            "reason": str(exc),
        }
        unpublished_path.write_text(json.dumps(meta, indent=2))
        return [], meta
    finally:
        if owns_session and session is not None:
            session.close()

    raw_path.write_bytes(raw)
    raw_sha256 = hashlib.sha256(raw).hexdigest()

    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pylist(rows)
    pq.write_table(table, rows_path)
    parquet_sha256 = hashlib.sha256(rows_path.read_bytes()).hexdigest()

    meta = {
        "symbol": symbol,
        "binance_symbol": binance_symbol,
        "month": month,
        "status": "published",
        "source_url": source_url,
        "received_ms": received_ms,
        "raw_sha256": raw_sha256,
        "parquet_sha256": parquet_sha256,
        "coverage": coverage,
        "row_count": len(rows),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return rows, meta


def aggregate_funding_to_nyse_buckets(
    symbol: str,
    nyse_dates: list[str],
    funding_rows: list[dict[str, Any]],
    *,
    allow_eval: bool = False,
) -> pl.DataFrame:
    """Aggregate funding rows into NYSE session buckets."""
    _validate_nyse_dates(nyse_dates, allow_eval=allow_eval)

    if not nyse_dates:
        return pl.DataFrame(schema=FUNDING_BUCKET_SCHEMA)

    starts = [_start_of_day_ms(d) for d in nyse_dates]
    ends = [_end_of_day_ms(d) for d in nyse_dates]
    expected_days = []
    for k in range(len(nyse_dates)):
        if k == 0:
            expected_days.append(1)
        else:
            delta = datetime.strptime(nyse_dates[k], "%Y-%m-%d") - datetime.strptime(nyse_dates[k - 1], "%Y-%m-%d")
            expected_days.append(delta.days)

    bucket_starts = []
    for k in range(len(nyse_dates)):
        if k == 0:
            bucket_starts.append(starts[k])
        else:
            bucket_starts.append(ends[k - 1])
    bucket_ends = ends

    slot_map: dict[str, dict[int, float]] = {}
    for row in funding_rows:
        if not isinstance(row, dict):
            continue
        event_ms = row.get("event_ms")
        rate = row.get("rate")
        if not isinstance(event_ms, int) or isinstance(event_ms, bool):
            continue
        if isinstance(rate, bool) or not isinstance(rate, (int, float)):
            continue
        if event_ms < starts[0] or event_ms > ends[-1]:
            continue
        idx = bisect.bisect_left(bucket_ends, event_ms)
        if idx >= len(bucket_ends):
            continue
        if (idx == 0 and event_ms < bucket_starts[0]) or (idx > 0 and event_ms <= bucket_starts[idx]) or event_ms > bucket_ends[idx]:
            continue
        slot_map.setdefault(nyse_dates[idx], {})
        if event_ms in slot_map[nyse_dates[idx]]:
            existing = slot_map[nyse_dates[idx]][event_ms]
            if abs(existing - float(rate)) > 1e-12:
                raise ValueError(f"conflicting rates for event_ms {event_ms}")
        else:
            slot_map[nyse_dates[idx]][event_ms] = float(rate)

    rows = []
    for k, date_str in enumerate(nyse_dates):
        slots = slot_map.get(date_str, {})
        n_slots = len(slots)
        raw_sum = float(sum(slots.values()))
        expected = expected_days[k]
        has_real = n_slots >= (3 * expected - 1)
        funding_sum = raw_sum if has_real else 0.0
        funding_day_mean = raw_sum / float(expected) if has_real else None
        if funding_day_mean is not None:
            if not math.isfinite(funding_day_mean):
                raise ValueError("funding_day_mean must be finite")
        if not math.isfinite(funding_sum):
            raise ValueError("funding_sum must be finite")
        rows.append({
            "symbol": symbol,
            "date": date_str,
            "expected_days": expected,
            "n_funding_slots": n_slots,
            "has_real_funding_8h": has_real,
            "funding_sum": funding_sum,
            "raw_funding_sum": raw_sum,
            "funding_day_mean": funding_day_mean,
        })

    return pl.DataFrame(rows, schema=FUNDING_BUCKET_SCHEMA)


def load_dev_crypto_funding(
    nyse_dates: list[str],
    start_month: str = "2019-09",
    end_month: str = "2023-12",
    symbols: tuple[str, ...] = ("BTC", "ETH", "SOL"),
    cache_dir: Path | None = None,
    allow_eval: bool = False,
    fetcher: Callable | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Load dev crypto funding for NYSE buckets and build a manifest."""
    months = validate_funding_month_range(start_month, end_month, allow_eval=allow_eval)
    _validate_nyse_dates(nyse_dates, allow_eval=allow_eval)
    for symbol in symbols:
        if symbol not in CRYPTO_FUNDING_SYMBOLS:
            raise ValueError(f"unknown crypto funding symbol: {symbol!r}")
    cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_FUNDING_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)

    combined_rows: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {
        "start_month": start_month,
        "end_month": end_month,
        "max_month_loaded": months[-1] if months else None,
        "symbols": {},
        "coverage_summary": {},
        "sha256_by_month": {},
        "nyse_bucket_stats": {},
    }

    for symbol in symbols:
        binance_symbol = CRYPTO_FUNDING_SYMBOLS[symbol]
        published_months: list[str] = []
        unpublished_months: list[str] = []
        pre_listing_months: list[str] = []
        sha256_by_month: dict[str, str] = {}
        coverage_summary: dict[str, Any] = {}

        session = requests.Session() if fetcher is None else None
        try:
            funding_rows: list[dict[str, Any]] = []
            for month in months:
                rows, meta = fetch_symbol_funding_month(
                    symbol, month, cache_dir, session=session, fetcher=fetcher, allow_eval=allow_eval
                )
                status = meta.get("status")
                if status == "pre_listing":
                    pre_listing_months.append(month)
                    unpublished_months.append(month)
                    coverage_summary[month] = {"status": "pre_listing", "reason": meta.get("reason")}
                    continue
                if status == "unpublished":
                    unpublished_months.append(month)
                    coverage_summary[month] = {"status": "unpublished", "reason": meta.get("reason")}
                    continue
                published_months.append(month)
                sha256_by_month[month] = meta.get("raw_sha256")
                coverage_summary[month] = {
                    "status": "published",
                    "coverage": meta.get("coverage"),
                    "row_count": meta.get("row_count"),
                }
                funding_rows.extend(rows)

            manifest["symbols"][binance_symbol] = {
                "published_months": published_months,
                "unpublished_months": unpublished_months,
                "pre_listing_months": pre_listing_months,
                "coverage_summary": coverage_summary,
                "sha256_by_month": sha256_by_month,
            }

            buckets = aggregate_funding_to_nyse_buckets(symbol, nyse_dates, funding_rows, allow_eval=allow_eval)
            combined_rows.extend(buckets.to_dicts())

            manifest["sha256_by_month"][binance_symbol] = sha256_by_month
        finally:
            if session is not None:
                session.close()

    combined_df = pl.DataFrame(combined_rows, schema=FUNDING_BUCKET_SCHEMA)
    if len(combined_df) > 0:
        combined_df = combined_df.sort(["date", "symbol"])

    total_bars = len(combined_df)
    real_bars = combined_df["has_real_funding_8h"].sum() if total_bars > 0 else 0
    coverage_fraction = float(real_bars) / float(total_bars) if total_bars > 0 else 0.0

    manifest["nyse_bucket_stats"] = {
        "total_bars": total_bars,
        "real_bars": int(real_bars),
        "coverage_fraction": coverage_fraction,
    }

    manifest_path = cache_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    return combined_df, manifest
