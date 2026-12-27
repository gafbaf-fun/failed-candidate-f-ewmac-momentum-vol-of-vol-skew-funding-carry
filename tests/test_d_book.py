"""Offline unit tests for the Hyperliquid l2Book parser."""

import json

import pytest

from ml_bot.d_book import parse_book


def encode(payload) -> bytes:
    return json.dumps(payload).encode()


def book(coin="BTC", time=1797047956432, levels=None):
    if levels is None:
        levels = [[{"px": "100", "sz": "2", "n": 1}], [{"px": "101", "sz": "3", "n": 2}]]
    return {"coin": coin, "time": time, "levels": levels}


def test_parse_sample_payload():
    raw = b'{"coin":"BTC","time":1797047956432,"levels":[[{"px":"100","sz":"2","n":1}],[{"px":"101","sz":"3","n":2}]]}'
    row = parse_book(raw, "BTC")
    assert row == {"event_ms": 1797047956432, "end_ms": 1797047956432,
                   "best_bid": 100.0, "best_ask": 101.0, "spread": 1.0,
                   "bid_size": 2.0, "ask_size": 3.0}
    assert isinstance(row["event_ms"], int)
    assert isinstance(row["end_ms"], int)
    for key in ("best_bid", "best_ask", "spread", "bid_size", "ask_size"):
        assert isinstance(row[key], float)


def test_best_bid_and_ask_come_from_best_levels():
    payload = book(levels=[[{"px": "99", "sz": "5", "n": 1}, {"px": "100", "sz": "2", "n": 1}],
                        [{"px": "102", "sz": "7", "n": 1}, {"px": "101", "sz": "4", "n": 1}]])
    row = parse_book(encode(payload), "BTC")
    assert row["best_bid"] == 100.0
    assert row["best_ask"] == 101.0
    assert row["spread"] == 1.0
    assert row["bid_size"] == 2.0
    assert row["ask_size"] == 4.0


def test_sizes_sum_at_the_best_price():
    payload = book(levels=[[{"px": "100", "sz": "1", "n": 1}, {"px": "100", "sz": "3", "n": 1}],
                        [{"px": "101", "sz": "2", "n": 1}, {"px": "101", "sz": "5", "n": 1}]])
    row = parse_book(encode(payload), "BTC")
    assert row["bid_size"] == 4.0
    assert row["ask_size"] == 7.0


def test_numeric_price_and_size_values_are_accepted():
    payload = book(levels=[[{"px": 100, "sz": 2}], [{"px": 101, "sz": 3}]])
    row = parse_book(encode(payload), "BTC")
    assert row["best_bid"] == 100.0
    assert row["best_ask"] == 101.0
    assert row["bid_size"] == 2.0
    assert row["ask_size"] == 3.0


def test_bytearray_payload_is_accepted():
    raw = bytearray(encode(book()))
    assert parse_book(raw, "BTC")["best_bid"] == 100.0


def test_reject_wrong_coin():
    raw = encode(book(coin="ETH"))
    with pytest.raises(ValueError):
        parse_book(raw, "BTC")


def test_reject_missing_coin():
    payload = book()
    del payload["coin"]
    with pytest.raises(ValueError):
        parse_book(encode(payload), "BTC")


def test_reject_unparseable_payload():
    for raw in (b"", b"not json", b"[1,2]"):
        with pytest.raises(ValueError):
            parse_book(raw, "BTC")


def test_reject_missing_time():
    payload = book()
    del payload["time"]
    with pytest.raises(ValueError):
        parse_book(encode(payload), "BTC")


@pytest.mark.parametrize("time", ["123", 1.5, None, True, [1]])
def test_reject_bad_timestamp(time):
    payload = book()
    payload["time"] = time
    with pytest.raises(ValueError):
        parse_book(encode(payload), "BTC")


@pytest.mark.parametrize("levels", [
    [],
    [[]],
    [[], []],
    [[{"px": "100", "sz": "1"}], []],
    [[], [{"px": "101", "sz": "1"}]],
    [[{"px": "100", "sz": "1"}]],
    "nope",
])
def test_reject_empty_or_malformed_levels(levels):
    payload = book(levels=levels)
    with pytest.raises(ValueError):
        parse_book(encode(payload), "BTC")


def test_reject_missing_levels():
    payload = book()
    del payload["levels"]
    with pytest.raises(ValueError):
        parse_book(encode(payload), "BTC")


@pytest.mark.parametrize("levels", [
    [[{"px": "101", "sz": "1"}], [{"px": "100", "sz": "1"}]],
    [[{"px": "100", "sz": "1"}], [{"px": "100", "sz": "1"}]],
    [[{"px": "100", "sz": "1"}], [{"px": "99", "sz": "1"}]],
])
def test_reject_crossed_book(levels):
    payload = book(levels=levels)
    with pytest.raises(ValueError):
        parse_book(encode(payload), "BTC")


@pytest.mark.parametrize("level", [
    {"sz": "1"},
    {"px": "100"},
    {"px": "0", "sz": "1"},
    {"px": "-1", "sz": "1"},
    {"px": "NaN", "sz": "1"},
    {"px": "Infinity", "sz": "1"},
    {"px": "abc", "sz": "1"},
    {"px": None, "sz": "1"},
    {"px": [], "sz": "1"},
])
def test_reject_bad_bid_price(level):
    payload = book(levels=[[level], [{"px": "101", "sz": "1"}]])
    with pytest.raises(ValueError):
        parse_book(encode(payload), "BTC")


@pytest.mark.parametrize("level", [
    {"px": "100"},
    {"px": "100", "sz": "0"},
    {"px": "100", "sz": "-2"},
    {"px": "100", "sz": "NaN"},
    {"px": "100", "sz": "Infinity"},
    {"px": "100", "sz": "abc"},
    {"px": "100", "sz": None},
])
def test_reject_bad_ask_size(level):
    payload = book(levels=[[{"px": "99", "sz": "1"}], [level]])
    with pytest.raises(ValueError):
        parse_book(encode(payload), "BTC")
