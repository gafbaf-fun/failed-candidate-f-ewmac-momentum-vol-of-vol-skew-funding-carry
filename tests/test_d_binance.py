"""Offline tests for the Binance daily zipped CSV parser."""

import io
import zipfile
from datetime import datetime, UTC

import pytest

from ml_bot.d_binance import parse_zip

DAY = "2026-12-09"

CANDLE_HEADER = "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_vol,ignore"


def _day_start(day=DAY):
    moment = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=UTC)
    return int(moment.timestamp() * 1000)


def _zip_bytes(csv_text, name="data.csv"):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr(name, csv_text)
    return stream.getvalue()


def _candle_rows(count=3, skip=None, reverse=False, scale=1, header=None, values=None):
    start = _day_start()
    stamps = [start + i * 300000 for i in range(count) if i != skip]
    if reverse:
        stamps = stamps[::-1]
    lines = [header] if header else []
    for stamp in stamps:
        cell = stamp * scale
        if values is None:
            values = (1.5, 2.5, 0.5, 1.5, 10.0, 2.5)
        open_, high, low, close, volume, taker_buy = (str(v) for v in values)
        lines.append(",".join([
            str(cell), open_, high, low, close, volume, str(cell + 300000 * scale - 1),
            "100.0", "5", taker_buy, "50.0", "0",
        ]))
    return "\n".join(lines) + "\n"


def _metrics_csv(rows=None, symbol="BTCUSDT", header=None):
    if rows is None:
        rows = [(f"{DAY} 00:00:00", symbol, "109544.388"),
                (f"{DAY} 00:05:00", symbol, "109563.908"),
                (f"{DAY} 00:10:00", symbol, "109700.5")]
    lines = [header] if header else []
    lines.extend(f"{create},{sym},{oi}" for create, sym, oi in rows)
    return "\n".join(lines) + "\n"


def _fixture(kind):
    if kind == "metrics5m":
        samples = [(f"{DAY} {i//12:02}:{i%12*5:02}:00", "BTCUSDT", "109544.388")
                   for i in reversed(range(288))]
        return _zip_bytes(_metrics_csv(samples, header="create_time,symbol,sum_open_interest"))
    if kind == "spot5m":
        return _zip_bytes(_candle_rows(288, scale=1000, values=(
            47328.09, 47437.30, 47310.01, 47380.24, 57.4449, 24.98788)))
    return _zip_bytes(_candle_rows(288, header=CANDLE_HEADER, values=(
        47306.60, 47418, 47289, 47355.20, 588.706, 276.350)))


def _assert_candle_row(row):
    assert set(row) == {"event_ms", "end_ms", "open", "high", "low", "close", "volume", "taker_buy"}
    assert isinstance(row["event_ms"], int)
    assert isinstance(row["end_ms"], int)
    assert row["end_ms"] == row["event_ms"] + 300000
    for key in ("open", "high", "low", "close", "volume", "taker_buy"):
        assert isinstance(row[key], float)


def test_fixture_spot5m():
    rows = parse_zip(_fixture("spot5m"), "spot", "BTCUSDT", DAY)
    assert len(rows) == 288
    start = _day_start()
    events = [row["event_ms"] for row in rows]
    assert events == sorted(events)
    assert len(set(events)) == len(events)
    for event_ms in events:
        assert 0 <= event_ms - start < 86400000
        assert (event_ms - start) % 300000 == 0
    _assert_candle_row(rows[0])
    assert rows[0]["event_ms"] == start
    assert rows[0]["open"] == pytest.approx(47328.09)
    assert rows[0]["high"] == pytest.approx(47437.30)
    assert rows[0]["low"] == pytest.approx(47310.01)
    assert rows[0]["close"] == pytest.approx(47380.24)
    assert rows[0]["volume"] == pytest.approx(57.4449)
    assert rows[0]["taker_buy"] == pytest.approx(24.98788)


def test_fixture_perp5m_header():
    rows = parse_zip(_fixture("perp5m"), "perp", "BTCUSDT", DAY)
    assert len(rows) == 288
    _assert_candle_row(rows[0])
    assert rows[0]["event_ms"] == _day_start()
    assert rows[0]["open"] == pytest.approx(47306.60)
    assert rows[0]["taker_buy"] == pytest.approx(276.350)


def test_fixture_metrics():
    rows = parse_zip(_fixture("metrics5m"), "metrics", "BTCUSDT", DAY)
    assert len(rows) == 288
    for row in rows:
        assert set(row) == {"event_ms", "end_ms", "oi"}
        assert row["end_ms"] == row["event_ms"]
    assert rows[0]["event_ms"] == _day_start()
    assert rows[0]["oi"] == pytest.approx(109544.388)
    events = [row["event_ms"] for row in rows]
    assert events == sorted(events)
    assert len(set(events)) == len(events)


def test_metrics_wrong_symbol():
    payload = _fixture("metrics5m")
    with pytest.raises(ValueError, match="symbol"):
        parse_zip(payload, "metrics", "ETHUSDT", DAY)


def test_ms_and_us_timestamps():
    payload_ms = _zip_bytes(_candle_rows(count=2, scale=1))
    rows_ms = parse_zip(payload_ms, "spot", "BTCUSDT", DAY)
    payload_us = _zip_bytes(_candle_rows(count=2, scale=1000))
    rows_us = parse_zip(payload_us, "spot", "BTCUSDT", DAY)
    assert [row["event_ms"] for row in rows_ms] == [r["event_ms"] for r in rows_us]
    assert rows_ms[0]["event_ms"] % 300000 == 0


def test_gap_allowed():
    payload = _zip_bytes(_candle_rows(count=4, skip=1))
    rows = parse_zip(payload, "spot", "BTCUSDT", DAY)
    assert len(rows) == 3
    assert [row["event_ms"] for row in rows] == [
        _day_start() + i * 300000 for i in (0, 2, 3)
    ]


def test_unsorted_source():
    payload = _zip_bytes(_candle_rows(count=3, reverse=True))
    rows = parse_zip(payload, "spot", "BTCUSDT", DAY)
    assert [row["event_ms"] for row in rows] == [
        _day_start() + i * 300000 for i in range(3)
    ]


def test_metrics_headerless():
    payload = _zip_bytes(_metrics_csv())
    rows = parse_zip(payload, "metrics", "BTCUSDT", DAY)
    assert len(rows) == 3
    for row in rows:
        assert set(row) == {"event_ms", "end_ms", "oi"}
    assert rows[0]["event_ms"] == _day_start()
    assert rows[0]["oi"] == pytest.approx(109544.388)


def test_bad_kind():
    payload = _zip_bytes(_candle_rows(count=1))
    with pytest.raises(ValueError, match="kind"):
        parse_zip(payload, "foo", "BTCUSDT", DAY)


def test_bad_day():
    payload = _zip_bytes(_candle_rows(count=1))
    with pytest.raises(ValueError, match="day"):
        parse_zip(payload, "spot", "BTCUSDT", "2026/12/09")
    with pytest.raises(ValueError, match="day"):
        parse_zip(payload, "spot", "BTCUSDT", "2026-13-01")


def test_payload_not_zip():
    with pytest.raises(ValueError):
        parse_zip(b"not a zip", "spot", "BTCUSDT", DAY)


def test_missing_required_column():
    payload = _zip_bytes("open_time,open,high,low,volume\n1,2,3,4,5\n")
    with pytest.raises(ValueError, match="close"):
        parse_zip(payload, "spot", "BTCUSDT", DAY)


def test_row_wrong_column_count():
    payload = _zip_bytes("1,2,3\n")
    with pytest.raises(ValueError):
        parse_zip(payload, "spot", "BTCUSDT", DAY)


def test_header_row_wrong_column_count():
    payload = _zip_bytes(CANDLE_HEADER + "\n1,2,3\n")
    with pytest.raises(ValueError, match="columns"):
        parse_zip(payload, "spot", "BTCUSDT", DAY)


def test_off_grid_timestamp():
    start = _day_start()
    payload = _zip_bytes(f"{start + 1000},1.5,2.5,0.5,1.5,10.0,{start + 1000 + 299999},1.0,1,2.5,1.0,0\n")
    with pytest.raises(ValueError, match="cadence grid"):
        parse_zip(payload, "spot", "BTCUSDT", DAY)


def test_row_outside_day():
    start = _day_start()
    payload = _zip_bytes(f"{start + 86400000},1.5,2.5,0.5,1.5,10.0,{start + 86400000 + 299999},1.0,1,2.5,1.0,0\n")
    with pytest.raises(ValueError, match="outside day"):
        parse_zip(payload, "spot", "BTCUSDT", DAY)


def test_non_finite_and_non_numeric_values():
    for bad in ("nan", "inf", "abc", ""):
        payload = _zip_bytes(_candle_rows(count=1, values=(1.5, 2.5, 0.5, 1.5, bad, 2.5)))
        with pytest.raises(ValueError, match="not (finite|numeric)"):
            parse_zip(payload, "spot", "BTCUSDT", DAY)


def test_duplicate_event_ms():
    start = _day_start()
    payload = _zip_bytes(
        f"{start},1.5,2.5,0.5,1.5,10.0,{start + 299999},1.0,1,2.5,1.0,0\n"
        f"{start},1.5,2.5,0.5,1.5,10.0,{start + 299999},1.0,1,2.5,1.0,0\n"
    )
    with pytest.raises(ValueError, match="duplicate"):
        parse_zip(payload, "spot", "BTCUSDT", DAY)


def test_metrics_missing_symbol_column():
    payload = _zip_bytes("create_time,sum_open_interest\n2026-12-09 00:00:00,109544.388\n")
    with pytest.raises(ValueError, match="symbol"):
        parse_zip(payload, "metrics", "BTCUSDT", DAY)


def test_reject_quote_valued_interest():
    raw = _zip_bytes(_metrics_csv(header="create_time,symbol,sum_open_interest_value"))
    with pytest.raises(ValueError, match="oi"):
        parse_zip(raw, "metrics", "BTCUSDT", DAY)


def test_reject_wrong_duration():
    raw = _zip_bytes(_candle_rows(1).replace(str(_day_start()+299999), str(_day_start()+1799999)))
    with pytest.raises(ValueError, match="duration"):
        parse_zip(raw, "spot", "BTCUSDT", DAY)
