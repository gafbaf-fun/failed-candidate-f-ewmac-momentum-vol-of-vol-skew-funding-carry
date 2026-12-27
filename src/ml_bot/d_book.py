"""Hyperliquid public l2Book parsing for the Candidate D archive.

The public ``info`` endpoint answers ``{"type": "l2Book", "coin": ...}`` with a
book: ``{"coin": ..., "time": ..., "levels": [[bid levels], [ask levels]]}``.
Each level is ``{"px": ..., "sz": ..., "n": ...}``. ``parse_book`` turns the raw
bytes into a normalized quote row (event/end ms, best bid/ask, spread and the
sizes resting at those two prices). Bad payloads are rejected with ValueError.
"""

from __future__ import annotations

import json
import math


def _positive_float(value, what: str) -> float:
    """Return ``value`` as a float, requiring a finite positive number."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f"invalid {what}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"invalid {what}") from None
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"invalid {what}")
    return number


def _parse_side(entries, side: str) -> list[tuple[float, float]]:
    """Parse one side (list of level dicts) into (price, size) pairs."""
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"empty {side} side")
    levels = []
    for entry in entries:
        if not isinstance(entry, dict) or "px" not in entry or "sz" not in entry:
            raise ValueError(f"invalid {side} level")
        levels.append((_positive_float(entry["px"], f"{side} price"),
                       _positive_float(entry["sz"], f"{side} size")))
    return levels


def parse_book(payload: bytes, coin: str) -> dict:
    """Parse Hyperliquid l2Book JSON bytes for ``coin`` into a quote row."""
    if not isinstance(payload, (bytes, bytearray)):
        raise ValueError("payload must be bytes")
    try:
        data = json.loads(bytes(payload).decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise ValueError("payload is not JSON") from None
    if not isinstance(data, dict):
        raise ValueError("payload is not a JSON object")
    if data.get("coin") != coin:
        raise ValueError(f"wrong coin: {data.get('coin')!r} != {coin!r}")
    if "time" not in data:
        raise ValueError("bad timestamp")
    event_ms = data["time"]
    if isinstance(event_ms, bool) or not isinstance(event_ms, int) or event_ms < 0:
        raise ValueError("bad timestamp")
    raw_levels = data.get("levels")
    if not isinstance(raw_levels, list) or len(raw_levels) != 2:
        raise ValueError("bad levels")
    bid_levels = _parse_side(raw_levels[0], "bid")
    ask_levels = _parse_side(raw_levels[1], "ask")
    best_bid = max(price for price, _ in bid_levels)
    best_ask = min(price for price, _ in ask_levels)
    if best_bid >= best_ask:
        raise ValueError("crossed book")
    return {
        "event_ms": event_ms,
        "end_ms": event_ms,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "spread": best_ask - best_bid,
        "bid_size": sum(size for price, size in bid_levels if price == best_bid),
        "ask_size": sum(size for price, size in ask_levels if price == best_ask),
    }
