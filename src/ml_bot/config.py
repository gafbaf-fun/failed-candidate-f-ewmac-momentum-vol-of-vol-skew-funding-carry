"""Paths and the shared crypto universe."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_CACHE_DIR = PROJECT_ROOT / "data" / "cache"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Focused high-conviction crypto core (cleanest, deepest liquidity, lowest collapse risk)
CRYPTO_CORE_4: tuple[str, ...] = (
    "BTC",
    "ETH",
    "SOL",
    "HYPE",
)
