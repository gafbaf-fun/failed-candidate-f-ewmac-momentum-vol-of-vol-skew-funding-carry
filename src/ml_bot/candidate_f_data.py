"""Candidate F dev panel builder: macro ETFs + crypto (funding-aware)."""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import threading
import urllib.parse
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import polars as pl
import yfinance as yf

from .candidate_f_funding import load_dev_crypto_funding

MACRO_ETF_SYMBOLS: tuple[str, ...] = ("SPY", "QQQ", "IWM", "TLT", "IEF", "GLD", "SLV", "USO", "DBC", "UUP", "FXE", "FXY")
CRYPTO_SYMBOLS: tuple[str, ...] = ("BTC", "ETH", "SOL")
ALL_SYMBOLS: tuple[str, ...] = MACRO_ETF_SYMBOLS + CRYPTO_SYMBOLS
ASSET_CLASS_MAP: dict[str, str] = {"SPY": "Equity", "QQQ": "Equity", "IWM": "Equity", "TLT": "Bond", "IEF": "Bond", "GLD": "Metals", "SLV": "Metals", "USO": "Energy", "DBC": "BroadCmdty", "UUP": "FX", "FXE": "FX", "FXY": "FX", "BTC": "Crypto", "ETH": "Crypto", "SOL": "Crypto"}
CRYPTO_YF_MAP: dict[str, str] = {"BTC-USD": "BTC", "ETH-USD": "ETH", "SOL-USD": "SOL"}
BARS_PER_YEAR: float = 252.0
DEV1_WARMUP_START: str = "2005-01-03"
DEV1_EVAL_START: str = "2008-06-02"
DEV1_END: str = "2016-12-30"
DEV2_WARMUP_START: str = "2017-11-09"
DEV2_EVAL_START: str = "2020-09-01"
DEV2_END: str = "2023-12-29"
DEV2_FUNDING_START_MONTH: str = "2019-09"
DEV2_FUNDING_END_MONTH: str = "2023-12"
MAX_DEV_DATE: date = date(2023, 12, 31)
HOLDOUT_CUTOFF_DATE: str = "2024-01-01"
HOLDOUT_CUTOFF_TS_MS: int = int(datetime(2024, 1, 1, tzinfo=UTC).timestamp() * 1000)
KNOWN_YF_TIMEZONES: dict[str, str] = {
    **{sym: "America/New_York" for sym in MACRO_ETF_SYMBOLS},
    "BTC-USD": "UTC",
    "ETH-USD": "UTC",
    "SOL-USD": "UTC",
    "^VIX": "America/Chicago",
    "^IRX": "America/Chicago",
}
_YF_GUARD_LOCK = threading.RLock()
DEFAULT_DATA_CACHE_DIR: Path = Path(__file__).resolve().parents[2] / "data" / "cache" / "candidate_f"
CANDIDATE_F_PANEL_SCHEMA: dict[str, pl.DataType] = {"symbol": pl.Utf8, "asset_class": pl.Utf8, "date": pl.Utf8, "ts_ms": pl.Int64, "open": pl.Float64, "high": pl.Float64, "low": pl.Float64, "close": pl.Float64, "volume": pl.Float64, "expected_days": pl.Int64, "n_days_covered": pl.Int64, "has_expected_first_open": pl.Boolean, "n_funding_slots": pl.Int64, "has_real_funding_8h": pl.Boolean, "funding_sum": pl.Float64, "funding_day_mean": pl.Float64, "is_macro": pl.Boolean}


def _is_canonical_iso_date(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    try:
        return date.fromisoformat(val).isoformat() == val
    except (TypeError, ValueError):
        return False


def _nyse_close_ts_ms(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, 21, 0, 0, tzinfo=UTC).timestamp() * 1000)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _valid_ohlc(o: float, h: float, l: float, c: float) -> bool:
    return math.isfinite(o) and math.isfinite(h) and math.isfinite(l) and math.isfinite(c) and o > 0.0 and h > 0.0 and l > 0.0 and c > 0.0 and h >= l


def validate_dev_date_range(start: str, end: str | None, allow_eval: bool = False) -> tuple[date, date]:
    if end is None:
        raise ValueError("end is required")
    if not isinstance(start, str) or not isinstance(end, str):
        raise ValueError("start and end must be strings")
    if not _is_canonical_iso_date(start) or not _is_canonical_iso_date(end):
        raise ValueError("start and end must be canonical ISO YYYY-MM-DD strings")
    start_d = date.fromisoformat(start)
    end_d = date.fromisoformat(end)
    if start_d > end_d:
        raise ValueError("start > end")
    if not allow_eval and end >= HOLDOUT_CUTOFF_DATE:
        raise ValueError("end >= 2024-01-01 not allowed without allow_eval")
    return start_d, end_d


def validate_panel_timestamps_and_dates(
    df: pl.DataFrame,
    label: str = "panel",
    *,
    expected_start: str | None = None,
    expected_end: str | None = None,
    allow_eval: bool = False,
    require_ts_ms: bool = True,
) -> None:
    if df.height == 0:
        if (require_ts_ms and "ts_ms" not in df.columns) or "date" not in df.columns:
            raise ValueError(f"{label}: empty panel missing required date/ts_ms columns")
        return
    if "date" not in df.columns:
        raise ValueError(f"{label}: missing date column")
    check_ts = require_ts_ms or ("ts_ms" in df.columns)
    if check_ts and "ts_ms" not in df.columns:
        raise ValueError(f"{label}: missing ts_ms column")
    if check_ts:
        for d, ts in df.select(["date", "ts_ms"]).iter_rows():
            if not _is_canonical_iso_date(d):
                raise ValueError(f"{label}: invalid canonical ISO date {d!r}")
            if not allow_eval and d >= HOLDOUT_CUTOFF_DATE:
                raise ValueError(f"{label}: panel contains eval-period date {d!r} without allow_eval")
            if expected_start is not None and d < expected_start:
                raise ValueError(f"{label}: date {d!r} precedes expected_start {expected_start!r}")
            if expected_end is not None and d > expected_end:
                raise ValueError(f"{label}: date {d!r} exceeds expected_end {expected_end!r}")
            if isinstance(ts, bool) or not isinstance(ts, int):
                raise ValueError(f"{label}: invalid ts_ms {ts!r}")
            if not allow_eval and ts >= HOLDOUT_CUTOFF_TS_MS:
                raise ValueError(f"{label}: ts_ms {ts} crosses holdout cutoff without allow_eval")
            ts_date = datetime.fromtimestamp(ts / 1000.0, tz=UTC).strftime("%Y-%m-%d")
            if ts_date != d:
                raise ValueError(f"{label}: date {d!r} disagrees with UTC ts_ms date {ts_date!r} (ts_ms={ts})")
    else:
        for (d,) in df.select(["date"]).iter_rows():
            if not _is_canonical_iso_date(d):
                raise ValueError(f"{label}: invalid canonical ISO date {d!r}")
            if not allow_eval and d >= HOLDOUT_CUTOFF_DATE:
                raise ValueError(f"{label}: panel contains eval-period date {d!r} without allow_eval")
            if expected_start is not None and d < expected_start:
                raise ValueError(f"{label}: date {d!r} precedes expected_start {expected_start!r}")
            if expected_end is not None and d > expected_end:
                raise ValueError(f"{label}: date {d!r} exceeds expected_end {expected_end!r}")


@contextmanager
def historical_yfinance_guard(
    max_end_inclusive: str,
    *,
    allowed_tickers: set[str] | tuple[str, ...] | None = None,
    extra_ticker_timezones: dict[str, str] | None = None,
    allow_eval: bool = False,
):
    import pandas as pd
    import yfinance.base as yf_base
    import yfinance.cache as yf_cache
    import yfinance.data as yf_data
    import yfinance.ticker as yf_ticker

    if not _is_canonical_iso_date(max_end_inclusive):
        raise ValueError(f"max_end_inclusive must be canonical ISO YYYY-MM-DD, got {max_end_inclusive!r}")
    if not allow_eval and max_end_inclusive >= HOLDOUT_CUTOFF_DATE:
        raise ValueError("max_end_inclusive >= 2024-01-01 not allowed without allow_eval")

    known_tzs: dict[str, str] = {k.upper(): v for k, v in KNOWN_YF_TIMEZONES.items()}
    if extra_ticker_timezones:
        for k, v in extra_ticker_timezones.items():
            known_tzs[str(k).upper()] = v

    allowed_set: set[str] | None = None
    if allowed_tickers is not None:
        allowed_set = {str(t).upper() for t in allowed_tickers}
        unknown = sorted(t for t in allowed_set if t not in known_tzs)
        if unknown:
            raise ValueError(f"unknown ticker(s) for historical_yfinance_guard: {unknown}")

    end_excl_iso = (date.fromisoformat(max_end_inclusive) + timedelta(days=1)).isoformat()

    class _StaticTzCache:
        tz_db = None

        def lookup(self, tkr: str) -> str | None:
            return known_tzs.get(str(tkr).upper())

        def store(self, tkr: str, tz: Any) -> None:
            return None

    def _validate_yf_request(url: Any, params: Any) -> None:
        parsed = urllib.parse.urlsplit(str(url))
        if parsed.query or parsed.fragment:
            raise ValueError(f"Blocked Yahoo request with query or fragment: {url!r}")
        if parsed.scheme != "https" or not (parsed.hostname or "").lower().endswith(".finance.yahoo.com"):
            raise ValueError(f"Blocked Yahoo request with disallowed scheme or host: {url!r}")
        prefix = "/v8/finance/chart/"
        if not parsed.path.startswith(prefix):
            raise ValueError(f"Blocked non-chart Yahoo request path: {parsed.path!r}")
        ticker = urllib.parse.unquote(parsed.path[len(prefix):]).strip("/").upper()
        if not ticker or "/" in ticker:
            raise ValueError(f"Blocked invalid Yahoo chart ticker path: {parsed.path!r}")
        if ticker not in known_tzs:
            raise ValueError(f"Blocked Yahoo chart request for unknown ticker: {ticker!r}")
        if allowed_set is not None and ticker not in allowed_set:
            raise ValueError(f"Blocked Yahoo chart request for disallowed ticker: {ticker!r}")
        if not isinstance(params, Mapping):
            raise ValueError(f"Blocked Yahoo chart request for {ticker}: params must be a mapping")
        for key in params.keys():
            if str(key).lower() in {"range", "period"}:
                raise ValueError(f"Blocked Yahoo chart request for {ticker}: forbidden param {key!r}")
        p1 = params.get("period1")
        p2 = params.get("period2")
        if isinstance(p1, bool) or not isinstance(p1, int) or isinstance(p2, bool) or not isinstance(p2, int):
            raise ValueError(f"Blocked Yahoo chart request for {ticker}: period1/period2 must be ints")
        if p1 >= p2:
            raise ValueError(f"Blocked Yahoo chart request for {ticker}: period1={p1} >= period2={p2}")
        interval = str(params.get("interval", "")).lower()
        if interval != "1d":
            raise ValueError(f"Blocked Yahoo chart request for {ticker}: interval={interval!r} != '1d'")
        tz_name = known_tzs[ticker]
        max_p2 = int(pd.Timestamp(end_excl_iso, tz=tz_name).timestamp())
        if not allow_eval:
            max_p2 = min(max_p2, int(pd.Timestamp(HOLDOUT_CUTOFF_DATE, tz=tz_name).timestamp()))
        if p2 > max_p2:
            raise ValueError(f"Blocked Yahoo chart request for {ticker}: period2={p2} > max_p2={max_p2}")

    def _guarded_get_tz_cache():
        return _StaticTzCache()

    def _guarded_get_ticker_tz(self, timeout):
        tz = known_tzs.get(str(self.ticker).upper())
        if tz is None:
            raise ValueError(f"Unknown ticker timezone blocked by historical_yfinance_guard: {self.ticker!r}")
        self._tz = tz
        return tz

    def _guarded_fetch_ticker_tz(self, timeout):
        raise ValueError("Network timezone lookup blocked by historical_yfinance_guard")

    def _blocked_info_getter(self):
        raise ValueError("Current ticker info lookup blocked by historical_yfinance_guard")

    def _blocked_info_method(self, *args, **kwargs):
        raise ValueError("Current ticker info lookup blocked by historical_yfinance_guard")

    with _YF_GUARD_LOCK:
        orig_get_tz_cache = yf_cache.get_tz_cache
        orig_get_ticker_tz = yf_base.TickerBase._get_ticker_tz
        orig_fetch_ticker_tz = yf_base.TickerBase._fetch_ticker_tz
        orig_get_info = yf_base.TickerBase.get_info
        orig_get_fast_info = yf_base.TickerBase.get_fast_info
        had_base_info = "info" in yf_base.TickerBase.__dict__
        orig_base_info = yf_base.TickerBase.__dict__.get("info")
        had_base_fast_info = "fast_info" in yf_base.TickerBase.__dict__
        orig_base_fast_info = yf_base.TickerBase.__dict__.get("fast_info")
        had_ticker_info = "info" in yf_ticker.Ticker.__dict__
        orig_ticker_info = yf_ticker.Ticker.__dict__.get("info")
        had_ticker_fast_info = "fast_info" in yf_ticker.Ticker.__dict__
        orig_ticker_fast_info = yf_ticker.Ticker.__dict__.get("fast_info")
        orig_cache_get = yf_data.YfData.cache_get
        orig_get = yf_data.YfData.get
        orig_make_request = yf_data.YfData._make_request

        def _guarded_cache_get(self, url, params=None, timeout=30):
            _validate_yf_request(url, params)
            return orig_cache_get(self, url, params=params, timeout=timeout)

        def _guarded_get(self, url, params=None, timeout=30):
            _validate_yf_request(url, params)
            return orig_get(self, url, params=params, timeout=timeout)

        def _guarded_make_request(self, url, request_method, body=None, params=None, timeout=30, data=None, headers=None):
            _validate_yf_request(url, params)
            return orig_make_request(
                self,
                url,
                request_method,
                body=body,
                params=params,
                timeout=timeout,
                data=data,
                headers=headers,
            )

        if hasattr(orig_cache_get, "cache_clear"):
            orig_cache_get.cache_clear()

        blocked_prop = property(_blocked_info_getter)
        yf_cache.get_tz_cache = _guarded_get_tz_cache
        yf_base.TickerBase._get_ticker_tz = _guarded_get_ticker_tz
        yf_base.TickerBase._fetch_ticker_tz = _guarded_fetch_ticker_tz
        yf_base.TickerBase.get_info = _blocked_info_method
        yf_base.TickerBase.get_fast_info = _blocked_info_method
        yf_base.TickerBase.info = blocked_prop
        yf_base.TickerBase.fast_info = blocked_prop
        yf_ticker.Ticker.info = blocked_prop
        yf_ticker.Ticker.fast_info = blocked_prop
        yf_data.YfData.cache_get = _guarded_cache_get
        yf_data.YfData.get = _guarded_get
        yf_data.YfData._make_request = _guarded_make_request
        try:
            yield
        finally:
            if hasattr(orig_cache_get, "cache_clear"):
                orig_cache_get.cache_clear()
            yf_cache.get_tz_cache = orig_get_tz_cache
            yf_base.TickerBase._get_ticker_tz = orig_get_ticker_tz
            yf_base.TickerBase._fetch_ticker_tz = orig_fetch_ticker_tz
            yf_base.TickerBase.get_info = orig_get_info
            yf_base.TickerBase.get_fast_info = orig_get_fast_info
            if had_base_info:
                yf_base.TickerBase.info = orig_base_info
            else:
                delattr(yf_base.TickerBase, "info")
            if had_base_fast_info:
                yf_base.TickerBase.fast_info = orig_base_fast_info
            else:
                delattr(yf_base.TickerBase, "fast_info")
            if had_ticker_info:
                yf_ticker.Ticker.info = orig_ticker_info
            else:
                delattr(yf_ticker.Ticker, "info")
            if had_ticker_fast_info:
                yf_ticker.Ticker.fast_info = orig_ticker_fast_info
            else:
                delattr(yf_ticker.Ticker, "fast_info")
            yf_data.YfData.cache_get = orig_cache_get
            yf_data.YfData.get = orig_get
            yf_data.YfData._make_request = orig_make_request


def _default_yf_downloader(
    ticker_map: dict[str, str],
    start: str,
    end_inclusive: str,
    *,
    allow_eval: bool = False,
) -> pl.DataFrame:
    import pandas as pd

    validate_dev_date_range(start, end_inclusive, allow_eval=allow_eval)
    empty_schema = {
        "symbol": pl.Utf8,
        "date": pl.Utf8,
        "open": pl.Float64,
        "high": pl.Float64,
        "low": pl.Float64,
        "close": pl.Float64,
        "volume": pl.Float64,
    }
    end = (date.fromisoformat(end_inclusive) + timedelta(days=1)).isoformat()
    with historical_yfinance_guard(
        end_inclusive,
        allowed_tickers=set(ticker_map.keys()),
        allow_eval=allow_eval,
    ):
        raw = yf.download(list(ticker_map.keys()), start=start, end=end, auto_adjust=True, progress=False)
    if not isinstance(raw, pd.DataFrame) or raw.empty:
        return pl.DataFrame(schema=empty_schema)
    for idx_ts in raw.index:
        d = pd.Timestamp(idx_ts).strftime("%Y-%m-%d")
        if not allow_eval and d >= HOLDOUT_CUTOFF_DATE:
            raise ValueError(f"yfinance returned eval-period index date {d!r} without allow_eval")
    rows: list[pd.DataFrame] = []
    today_iso = datetime.now(UTC).date().isoformat()
    for ticker, symbol in ticker_map.items():
        if isinstance(raw.columns, pd.MultiIndex):
            if ("Close", ticker) not in raw.columns:
                continue
            close_s = raw[("Close", ticker)]
            open_s = raw[("Open", ticker)] if ("Open", ticker) in raw.columns else pd.Series(float("nan"), index=close_s.index)
            high_s = raw[("High", ticker)] if ("High", ticker) in raw.columns else pd.Series(float("nan"), index=close_s.index)
            low_s = raw[("Low", ticker)] if ("Low", ticker) in raw.columns else pd.Series(float("nan"), index=close_s.index)
            vol_s = raw[("Volume", ticker)] if ("Volume", ticker) in raw.columns else pd.Series(0.0, index=close_s.index)
            idx = close_s.index
        else:
            if "Close" not in raw.columns:
                continue
            close_s = raw["Close"]
            open_s = raw["Open"] if "Open" in raw.columns else pd.Series(float("nan"), index=raw.index)
            high_s = raw["High"] if "High" in raw.columns else pd.Series(float("nan"), index=raw.index)
            low_s = raw["Low"] if "Low" in raw.columns else pd.Series(float("nan"), index=raw.index)
            vol_s = raw["Volume"] if "Volume" in raw.columns else pd.Series(0.0, index=raw.index)
            idx = raw.index
        rows.append(pd.DataFrame({
            "symbol": symbol,
            "date": idx.strftime("%Y-%m-%d"),
            "open": open_s.values,
            "high": high_s.values,
            "low": low_s.values,
            "close": close_s.values,
            "volume": vol_s.values,
        }))
    if not rows:
        return pl.DataFrame(schema=empty_schema)
    combined = pd.concat(rows, ignore_index=True)
    combined = combined.dropna(subset=["open", "high", "low", "close"])
    combined = combined[(combined["date"] <= end_inclusive) & (combined["date"] < today_iso)]
    if combined.empty:
        return pl.DataFrame(schema=empty_schema)
    df = pl.from_pandas(combined).select([pl.col(c).cast(dt) for c, dt in empty_schema.items()])
    df = df.filter(
        (pl.col("open").is_finite()) & (pl.col("high").is_finite()) & (pl.col("low").is_finite()) & (pl.col("close").is_finite())
        & (pl.col("open") > 0.0) & (pl.col("high") > 0.0) & (pl.col("low") > 0.0) & (pl.col("close") > 0.0)
        & (pl.col("high") >= pl.col("low"))
    ).with_columns([
        pl.max_horizontal(["high", "open", "close"]).alias("high"),
        pl.min_horizontal(["low", "open", "close"]).alias("low"),
        pl.when(pl.col("volume").is_null() | pl.col("volume").is_nan() | pl.col("volume").is_infinite())
        .then(pl.lit(0.0))
        .otherwise(pl.col("volume").clip(lower_bound=0.0))
        .alias("volume"),
    ])
    return df


def aggregate_crypto_ohlcv_to_nyse(crypto_daily_df: pl.DataFrame, nyse_dates: list[str]) -> pl.DataFrame:
    schema = {"symbol": pl.Utf8, "date": pl.Utf8, "open": pl.Float64, "high": pl.Float64, "low": pl.Float64, "close": pl.Float64, "volume": pl.Float64, "n_days_covered": pl.Int64, "has_expected_first_open": pl.Boolean}
    if not nyse_dates:
        return pl.DataFrame(schema=schema)
    dates = [date.fromisoformat(d) for d in nyse_dates]
    for i in range(1, len(dates)):
        if dates[i] <= dates[i - 1]:
            raise ValueError("nyse_dates must be strictly ascending")
    expected_first_date_map: dict[str, str] = {nyse_dates[0]: nyse_dates[0]}
    for i in range(1, len(nyse_dates)):
        expected_first_date_map[nyse_dates[i]] = (dates[i - 1] + timedelta(days=1)).isoformat()
    df = crypto_daily_df.filter(
        (pl.col("open").is_finite() & pl.col("high").is_finite() & pl.col("low").is_finite() & pl.col("close").is_finite() & (pl.col("open") > 0.0) & (pl.col("high") > 0.0) & (pl.col("low") > 0.0) & (pl.col("close") > 0.0) & (pl.col("high") >= pl.col("low")))
    )
    df = df.with_columns([
        pl.max_horizontal(["high", "open", "close"]).alias("high"),
        pl.min_horizontal(["low", "open", "close"]).alias("low"),
        pl.when(pl.col("volume").is_null() | pl.col("volume").is_nan() | pl.col("volume").is_infinite()).then(pl.lit(0.0)).otherwise(pl.col("volume").clip(lower_bound=0.0)).alias("volume"),
    ])
    df = df.unique(["symbol", "date"], keep="last").sort(["symbol", "date"])
    out_rows: list[tuple[str, str, str, float, float, float, float, float]] = []
    first_nyse_date = nyse_dates[0]
    for sym, d, o, h, l, c, v in df.select(["symbol", "date", "open", "high", "low", "close", "volume"]).iter_rows():
        if d < first_nyse_date:
            continue
        idx = bisect.bisect_left(nyse_dates, d)
        if idx >= len(nyse_dates):
            continue
        out_rows.append((sym, nyse_dates[idx], d, o, h, l, c, v))
    agg: dict[tuple[str, str], list[tuple[str, float, float, float, float, float]]] = {}
    for sym, nyse_d, d, o, h, l, c, v in out_rows:
        agg.setdefault((sym, nyse_d), []).append((d, o, h, l, c, v))
    rows: list[tuple[str, str, float, float, float, float, float, int, bool]] = []
    for (sym, nyse_d), items in agg.items():
        first = items[0]
        last = items[-1]
        has_expected_first_open = first[0] == expected_first_date_map[nyse_d]
        rows.append((sym, nyse_d, first[1], max(i[2] for i in items), min(i[3] for i in items), last[4], sum(i[5] for i in items), len(items), has_expected_first_open))
    rows.sort(key=lambda r: (r[0], r[1]))
    if not rows:
        return pl.DataFrame(schema=schema)
    out = pl.DataFrame({
        "symbol": [r[0] for r in rows],
        "date": [r[1] for r in rows],
        "open": [r[2] for r in rows],
        "high": [r[3] for r in rows],
        "low": [r[4] for r in rows],
        "close": [r[5] for r in rows],
        "volume": [float(r[6]) for r in rows],
        "n_days_covered": [r[7] for r in rows],
        "has_expected_first_open": [r[8] for r in rows],
    })
    out = out.select([pl.col(c).cast(dt) for c, dt in schema.items()])
    return out


def check_candidate_f_panel_qa(df: pl.DataFrame, allow_eval: bool = False) -> dict[str, Any]:
    validate_panel_timestamps_and_dates(
        df,
        label="qa_panel",
        allow_eval=allow_eval,
        require_ts_ms=(df.height > 0),
    )
    invalid_ohlc_count = df.filter(
        (pl.col("open").is_null() | ~pl.col("open").is_finite()) | (pl.col("open") <= 0.0)
        | (pl.col("high").is_null() | ~pl.col("high").is_finite()) | (pl.col("high") <= 0.0)
        | (pl.col("low").is_null() | ~pl.col("low").is_finite()) | (pl.col("low") <= 0.0)
        | (pl.col("close").is_null() | ~pl.col("close").is_finite()) | (pl.col("close") <= 0.0)
        | (pl.col("high").is_null() | pl.col("low").is_null()) | (pl.col("high") < pl.col("low"))
    ).height
    duplicate_key_count = df.height - df.unique(["symbol", "date"]).height
    incomplete_expr = (
        pl.col("n_days_covered").is_null()
        | pl.col("expected_days").is_null()
        | (pl.col("n_days_covered") < pl.col("expected_days"))
    )
    if "has_expected_first_open" in df.columns:
        incomplete_expr = (
            incomplete_expr
            | pl.col("has_expected_first_open").is_null()
            | (~pl.col("has_expected_first_open"))
        )
    incomplete_crypto_bucket_count = df.filter(~pl.col("is_macro") & incomplete_expr).height
    etf_large_return_flags: list[dict[str, Any]] = []
    macro = df.filter(pl.col("is_macro"))
    for sym in macro["symbol"].unique().to_list():
        s = macro.filter(pl.col("symbol") == sym).sort("date")
        closes = s["close"].to_list()
        dates = s["date"].to_list()
        for i in range(1, len(closes)):
            if closes[i - 1] == 0.0:
                continue
            ret = closes[i] / closes[i - 1] - 1.0
            if abs(ret) > 0.25:
                etf_large_return_flags.append({"symbol": sym, "date": dates[i], "simple_return": float(ret)})
    per_symbol: dict[str, dict[str, Any]] = {}
    for sym in df["symbol"].unique().to_list():
        s = df.filter(pl.col("symbol") == sym).sort("date")
        real_funding_bars = s.filter(pl.col("has_real_funding_8h")).height
        per_symbol[sym] = {
            "first_date": s["date"].min(),
            "last_date": s["date"].max(),
            "n_bars": s.height,
            "real_funding_bars": real_funding_bars,
            "real_funding_share": real_funding_bars / s.height if s.height > 0 else 0.0,
        }
    return {
        "row_count": df.height,
        "min_date": df["date"].min() if df.height > 0 else None,
        "max_date": df["date"].max() if df.height > 0 else None,
        "invalid_ohlc_count": invalid_ohlc_count,
        "duplicate_key_count": duplicate_key_count,
        "incomplete_crypto_bucket_count": incomplete_crypto_bucket_count,
        "etf_large_return_flags": etf_large_return_flags,
        "per_symbol": per_symbol,
    }


def _validate_cached_coverage(
    panel: pl.DataFrame, macro_symbols: tuple[str, ...], crypto_symbols: tuple[str, ...]
) -> None:
    # Reconstruct bucket lengths from the same SPY sessions used on a fresh build.
    sessions = panel.filter(pl.col("symbol") == "SPY").select("date").sort("date")
    sessions = sessions.with_columns(
        pl.col("date").str.to_date().diff().dt.total_days().fill_null(1).alias("session_days")
    )
    if sessions.is_empty() or panel.select("symbol", "date").is_duplicated().any():
        raise ValueError("invalid cached panel sessions; use force_refresh=True")
    rows = panel.join(sessions, on="date", how="left")
    macro = pl.col("is_macro")
    expected = pl.col("expected_days")
    covered = pl.col("n_days_covered")
    first = pl.col("has_expected_first_open")
    slots = pl.col("n_funding_slots")
    real = pl.col("has_real_funding_8h")
    total = pl.col("funding_sum")
    mean = pl.col("funding_day_mean")
    valid = (
        (expected == pl.col("session_days"))
        & first.is_not_null()
        & (covered >= 1) & (covered <= expected)
        & (slots >= 0)
        & pl.when(macro)
        .then(pl.col("symbol").is_in(macro_symbols) & first & (covered == 1) & (slots == 0))
        .otherwise(pl.col("symbol").is_in(crypto_symbols) & (first | (covered < expected)))
        & macro.is_not_null()
        & real.is_not_null()
        & pl.when(real)
        .then(
            ~macro & first & (covered == expected) & (slots >= 3 * expected - 1)
            & total.is_finite() & mean.is_finite() & (mean == total / expected)
        )
        .otherwise((total == 0.0) & mean.is_null())
    )
    if not rows.select(valid.fill_null(False).all()).item():
        raise ValueError("invalid cached coverage or funding; use force_refresh=True")


def build_candidate_f_panel(
    name: str,
    start: str,
    end: str | None,
    macro_symbols: tuple[str, ...] = MACRO_ETF_SYMBOLS,
    crypto_symbols: tuple[str, ...] = (),
    funding_start_month: str | None = None,
    funding_end_month: str | None = None,
    cache_dir: Path | None = None,
    funding_cache_dir: Path | None = None,
    force_refresh: bool = False,
    allow_eval: bool = False,
    yf_downloader: Callable | None = None,
    funding_fetcher: Callable | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    start_d, end_d = validate_dev_date_range(start, end, allow_eval=allow_eval)
    cache_dir = cache_dir if cache_dir is not None else DEFAULT_DATA_CACHE_DIR
    parquet_path = cache_dir / f"{name}_{start}_{end}.parquet"
    manifest_path = cache_dir / f"{name}_{start}_{end}_manifest.json"
    if not force_refresh and parquet_path.exists() and manifest_path.exists():
        with manifest_path.open() as fh:
            manifest = json.load(fh)
        if manifest.get("start") is not None and manifest.get("start") != start:
            raise ValueError("manifest start mismatch")
        if manifest.get("end") is not None and manifest.get("end") != end:
            raise ValueError("manifest end mismatch")
        max_date = manifest.get("max_date")
        min_date = manifest.get("min_date")
        if not _is_canonical_iso_date(max_date) or not (start <= max_date <= end):
            raise ValueError("manifest max_date invalid")
        if not allow_eval and max_date >= HOLDOUT_CUTOFF_DATE:
            raise ValueError("manifest max_date crosses holdout cutoff")
        row_count = manifest.get("row_count")
        if type(row_count) is not int or row_count <= 0:
            raise ValueError("manifest row_count invalid")
        if not _is_canonical_iso_date(min_date) or not (start <= min_date <= max_date):
            raise ValueError("manifest min_date invalid")
        req_symbols = sorted(set(macro_symbols) | set(crypto_symbols))
        cached_symbols = manifest.get("requested_symbols", manifest.get("symbols"))
        if cached_symbols is not None and sorted(cached_symbols) != req_symbols:
            raise ValueError("cached symbols mismatch requested symbols")
        parquet_sha256 = manifest.get("parquet_sha256")
        if parquet_sha256 is None:
            raise ValueError("manifest missing parquet_sha256")
        if _sha256_file(parquet_path) != parquet_sha256:
            raise ValueError("parquet sha mismatch")
        cached_df = pl.read_parquet(parquet_path)
        if dict(cached_df.schema) != CANDIDATE_F_PANEL_SCHEMA:
            raise ValueError("obsolete or invalid cached panel schema; use force_refresh=True")
        validate_panel_timestamps_and_dates(
            cached_df,
            label=name,
            expected_start=start,
            expected_end=end,
            allow_eval=allow_eval,
            require_ts_ms=True,
        )
        if (cached_df.height, cached_df["date"].min(), cached_df["date"].max()) != (
            row_count, min_date, max_date
        ):
            raise ValueError("cached row_count or date bounds mismatch manifest; use force_refresh=True")
        _validate_cached_coverage(cached_df, macro_symbols, crypto_symbols)
        return cached_df, manifest
    cache_dir.mkdir(parents=True, exist_ok=True)
    if yf_downloader is not None:
        dl = yf_downloader
    else:
        def dl(ticker_map: dict[str, str], s: str, e: str) -> pl.DataFrame:
            return _default_yf_downloader(ticker_map, s, e, allow_eval=allow_eval)
    macro_df = dl({s: s for s in macro_symbols}, start, end)
    macro_df = macro_df.filter(
        (pl.col("open").is_finite() & pl.col("high").is_finite() & pl.col("low").is_finite() & pl.col("close").is_finite() & (pl.col("open") > 0.0) & (pl.col("high") > 0.0) & (pl.col("low") > 0.0) & (pl.col("close") > 0.0) & (pl.col("high") >= pl.col("low")))
    )
    macro_df = macro_df.with_columns([
        pl.max_horizontal(["high", "open", "close"]).alias("high"),
        pl.min_horizontal(["low", "open", "close"]).alias("low"),
        pl.when(pl.col("volume").is_null() | pl.col("volume").is_nan() | pl.col("volume").is_infinite()).then(pl.lit(0.0)).otherwise(pl.col("volume").clip(lower_bound=0.0)).alias("volume"),
    ])
    macro_df = macro_df.unique(["symbol", "date"], keep="last").sort(["symbol", "date"])
    spy = macro_df.filter(pl.col("symbol") == "SPY")
    nyse_dates = sorted(spy["date"].unique().to_list())
    if not nyse_dates:
        raise ValueError("SPY missing")
    ts_ms_list = [_nyse_close_ts_ms(date.fromisoformat(d)) for d in nyse_dates]
    expected_days = [1]
    for i in range(1, len(nyse_dates)):
        expected_days.append((date.fromisoformat(nyse_dates[i]) - date.fromisoformat(nyse_dates[i - 1])).days)
    nyse_table = pl.DataFrame({"date": nyse_dates, "ts_ms": ts_ms_list, "expected_days": expected_days})
    macro_frame = macro_df.join(nyse_table, on="date", how="inner")
    macro_frame = macro_frame.with_columns([
        pl.Series([ASSET_CLASS_MAP.get(s, "Equity") for s in macro_frame["symbol"]]).alias("asset_class"),
        pl.lit(1).alias("n_days_covered"),
        pl.lit(True).alias("has_expected_first_open"),
        pl.lit(0).alias("n_funding_slots"),
        pl.lit(False).alias("has_real_funding_8h"),
        pl.lit(0.0).alias("funding_sum"),
        pl.lit(None, dtype=pl.Float64).alias("funding_day_mean"),
        pl.lit(True).alias("is_macro"),
    ])
    if crypto_symbols:
        crypto_yf_map = {yf_s: sym for yf_s, sym in CRYPTO_YF_MAP.items() if sym in crypto_symbols}
        crypto_daily = dl(crypto_yf_map, start, end)
        crypto_daily = crypto_daily.filter(
            (pl.col("open").is_finite() & pl.col("high").is_finite() & pl.col("low").is_finite() & pl.col("close").is_finite() & (pl.col("open") > 0.0) & (pl.col("high") > 0.0) & (pl.col("low") > 0.0) & (pl.col("close") > 0.0) & (pl.col("high") >= pl.col("low")))
        )
        crypto_daily = crypto_daily.with_columns([
            pl.max_horizontal(["high", "open", "close"]).alias("high"),
            pl.min_horizontal(["low", "open", "close"]).alias("low"),
            pl.when(pl.col("volume").is_null() | pl.col("volume").is_nan() | pl.col("volume").is_infinite()).then(pl.lit(0.0)).otherwise(pl.col("volume").clip(lower_bound=0.0)).alias("volume"),
        ])
        crypto_daily = crypto_daily.unique(["symbol", "date"], keep="last").sort(["symbol", "date"])
        crypto_agg = aggregate_crypto_ohlcv_to_nyse(crypto_daily, nyse_dates)
        funding_df, funding_manifest = load_dev_crypto_funding(
            nyse_dates,
            start_month=(funding_start_month or start[:7]),
            end_month=(funding_end_month or end[:7]),
            symbols=crypto_symbols,
            cache_dir=funding_cache_dir,
            allow_eval=allow_eval,
            fetcher=funding_fetcher,
        )
        funding_cols = ["symbol", "date", "n_funding_slots", "has_real_funding_8h", "funding_sum", "funding_day_mean"]
        funding_sub = funding_df.select(funding_cols)
        crypto_agg = crypto_agg.join(funding_sub, on=["symbol", "date"], how="left")
        crypto_agg = crypto_agg.with_columns([
            pl.when(pl.col("n_funding_slots").is_null()).then(pl.lit(0)).otherwise(pl.col("n_funding_slots")).alias("n_funding_slots"),
            pl.when(pl.col("has_real_funding_8h").is_null()).then(pl.lit(False)).otherwise(pl.col("has_real_funding_8h")).alias("has_real_funding_8h"),
            pl.when(pl.col("funding_sum").is_null()).then(pl.lit(0.0)).otherwise(pl.col("funding_sum")).alias("funding_sum"),
            pl.when(pl.col("has_real_funding_8h")).then(pl.col("funding_day_mean")).otherwise(pl.lit(None)).alias("funding_day_mean"),
        ])
        crypto_agg = crypto_agg.join(nyse_table, on="date", how="inner")
        bucket_complete = pl.col("has_expected_first_open") & (pl.col("n_days_covered") >= pl.col("expected_days"))
        crypto_agg = crypto_agg.with_columns([
            (pl.col("has_real_funding_8h") & bucket_complete).alias("has_real_funding_8h"),
        ]).with_columns([
            pl.when(pl.col("has_real_funding_8h")).then(pl.col("funding_sum")).otherwise(pl.lit(0.0)).alias("funding_sum"),
            pl.when(pl.col("has_real_funding_8h")).then(pl.col("funding_day_mean")).otherwise(pl.lit(None, dtype=pl.Float64)).alias("funding_day_mean"),
            pl.lit("Crypto").alias("asset_class"),
            pl.lit(False).alias("is_macro"),
        ])
    else:
        crypto_agg = None
    cast_exprs = [pl.col(c).cast(dt) for c, dt in CANDIDATE_F_PANEL_SCHEMA.items()]
    if crypto_agg is not None:
        panel = pl.concat([macro_frame.select(cast_exprs), crypto_agg.select(cast_exprs)], how="vertical")
    else:
        panel = macro_frame.select(cast_exprs)
    panel = panel.select(cast_exprs)
    panel = panel.unique(["ts_ms", "symbol"], keep="last").sort(["ts_ms", "symbol"])
    validate_panel_timestamps_and_dates(
        panel,
        label=name,
        expected_start=start,
        expected_end=end,
        allow_eval=allow_eval,
        require_ts_ms=True,
    )
    qa = check_candidate_f_panel_qa(panel, allow_eval=allow_eval)
    panel.write_parquet(parquet_path)
    parquet_sha256 = _sha256_file(parquet_path)
    manifest = {
        "name": name,
        "start": start,
        "end": end,
        "min_date": panel["date"].min() if panel.height > 0 else None,
        "max_date": panel["date"].max() if panel.height > 0 else None,
        "row_count": panel.height,
        "parquet_sha256": parquet_sha256,
        "requested_symbols": sorted(set(macro_symbols) | set(crypto_symbols)),
        "symbols": sorted(panel["symbol"].unique().to_list()),
        "qa": qa,
        "funding_manifest_summary": funding_manifest if crypto_symbols else None,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return panel, manifest


def load_dev_macro_2008_2016(cache_dir: Path | None = None, force_refresh: bool = False, allow_eval: bool = False, yf_downloader: Callable | None = None) -> tuple[pl.DataFrame, dict[str, Any]]:
    return build_candidate_f_panel(
        name="dev_macro_2008_2016",
        start=DEV1_WARMUP_START,
        end=DEV1_END,
        macro_symbols=MACRO_ETF_SYMBOLS,
        crypto_symbols=(),
        cache_dir=cache_dir,
        force_refresh=force_refresh,
        allow_eval=allow_eval,
        yf_downloader=yf_downloader,
    )


def load_dev_multi_2020_2023(cache_dir: Path | None = None, funding_cache_dir: Path | None = None, force_refresh: bool = False, allow_eval: bool = False, yf_downloader: Callable | None = None, funding_fetcher: Callable | None = None) -> tuple[pl.DataFrame, dict[str, Any]]:
    return build_candidate_f_panel(
        name="dev_multi_2020_2023",
        start=DEV2_WARMUP_START,
        end=DEV2_END,
        macro_symbols=MACRO_ETF_SYMBOLS,
        crypto_symbols=CRYPTO_SYMBOLS,
        funding_start_month=DEV2_FUNDING_START_MONTH,
        funding_end_month=DEV2_FUNDING_END_MONTH,
        cache_dir=cache_dir,
        funding_cache_dir=funding_cache_dir,
        force_refresh=force_refresh,
        allow_eval=allow_eval,
        yf_downloader=yf_downloader,
        funding_fetcher=funding_fetcher,
    )
