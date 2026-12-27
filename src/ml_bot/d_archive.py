"""Candidate D private archive. Each visible directory is a committed snapshot."""
import fcntl
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[2] / "data/candidate_d"
SYMBOLS = ("BTCUSDT", "ETHUSDT")


def now_ms():
    return time.time_ns() // 1_000_000


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch(session, url, body=None):
    for attempt in range(4):
        try:
            response = session.request("GET" if body is None else "POST", url,
                                       json=body, timeout=(5, 20))
            if response.status_code != 429 and response.status_code < 500:
                response.raise_for_status()
                return response.content, now_ms()
            retry = response.headers.get("Retry-After", "0")
            try:
                delay = float(retry)
            except ValueError:
                delay = parsedate_to_datetime(retry).timestamp() - time.time()
            if attempt == 3 or delay > 90:
                response.raise_for_status()
        except (requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError):
            if attempt == 3:
                raise
            delay = 0
        pause = max(delay, 2**attempt) + random.random()
        print(f"Retrying {url} after {pause:.1f}s", file=sys.stderr, flush=True)
        time.sleep(pause)


def versions(folder, asof=None):
    return sorted((p for p in folder.glob("[0-9]*") if p.is_dir() and p.name.isdigit()
                   and (asof is None or int(p.name) <= asof)), key=lambda p: int(p.name))


def read_snapshot(path):
    meta = json.loads((path / "manifest.json").read_text())
    if digest((path / "raw").read_bytes()) != meta["payload_hash"]:
        raise ValueError("raw checksum mismatch")
    data = (path / "rows.parquet").read_bytes()
    if digest(data) != meta["parquet_hash"]:
        raise ValueError("Parquet checksum mismatch")
    rows = pq.ParquetFile(pa.BufferReader(data)).read(use_threads=False).to_pylist()
    if (len(rows) != meta["count"] or int(path.name) != meta["received_ms"]
            or any(row["received_ms"] != int(path.name)
                   or row["payload_hash"] != meta["payload_hash"] for row in rows)):
        raise ValueError("snapshot identity mismatch")
    return rows


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def book_day(folder, asof):
    for event in versions(folder):
        available = versions(event, asof)
        if available:
            yield from read_snapshot(available[-1])


def commit(folder, payload, rows, received, **attrs):
    """Serialize writers. Atomic rename publishes raw, normalized and checkpoint together."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for stale in folder.glob(".pending-*"):
            if stale.is_dir() and not stale.is_symlink():
                shutil.rmtree(stale)
        prior = versions(folder)
        sha = digest(payload)
        if not rows or len({r["event_ms"] for r in rows}) != len(rows):
            raise ValueError("empty or duplicate snapshot")
        damaged = None
        if prior:
            last = prior[-1]
            try:
                existing = read_snapshot(last)
            except (ValueError, KeyError, FileNotFoundError, pa.ArrowInvalid):
                damaged = last
            else:
                if existing[0]["payload_hash"] == sha:
                    return last
            if received <= int(last.name):
                raise ValueError("out-of-order receipt or clock regression")
        info = dict(attrs, received_ms=received, payload_hash=sha,
                    first_received_ms=int(prior[0].name) if prior else received,
                    revision_ms=received if prior else None)
        if any(r.keys() & info.keys() for r in rows):
            raise ValueError("reserved metadata field")
        table = pa.Table.from_pylist([dict(r, **info) for r in sorted(rows, key=lambda x: x["event_ms"])])
        table = table.set_column(table.schema.get_field_index("revision_ms"), "revision_ms",
                                 table["revision_ms"].cast(pa.int64()))
        target = folder / str(received)
        with tempfile.TemporaryDirectory(dir=folder, prefix=".pending-") as tmp:
            stage = Path(tmp)
            (stage / "raw").write_bytes(payload)
            parquet = stage / "rows.parquet"
            pq.write_table(table, parquet, compression="zstd")
            info.update(parquet_hash=digest(parquet.read_bytes()), count=len(rows),
                        watermark_ms=max(r["end_ms"] for r in rows))
            (stage / "manifest.json").write_text(json.dumps(info, sort_keys=True))
            for file in stage.iterdir():
                with file.open("rb") as handle:
                    os.fsync(handle.fileno())
            sync_directory(stage)
            stage.rename(target)
            sync_directory(folder)
            if damaged:
                damaged.rename(folder / f".corrupt-{damaged.name}-{time.time_ns()}")
                sync_directory(folder)
                print(f"Quarantined damaged snapshot {damaged}", file=sys.stderr)
        return target


def download(session, kind, symbol, day, interval="5m"):
    market = "spot" if kind == "spot" else "futures/um"
    sub = "metrics" if kind == "metrics" else "klines"
    suffix = "metrics" if kind == "metrics" else interval
    path = f"{sub}/{symbol}/" + ("" if sub == "metrics" else f"{interval}/")
    url = f"https://data.binance.vision/data/{market}/daily/{path}{symbol}-{suffix}-{day}.zip"
    check, _ = fetch(session, url + ".CHECKSUM")
    payload, received = fetch(session, url)
    if check.decode().split()[0].lower() != digest(payload):
        raise ValueError("Binance checksum mismatch")
    return payload, received, url


def books(root, session):
    from .d_book import parse_book
    errors = []
    for coin in ("BTC", "ETH"):
        try:
            url = "https://api.hyperliquid.xyz/info"
            raw, received = fetch(session, url, {"type": "l2Book", "coin": coin})
            row = parse_book(raw, coin)
            event = row["event_ms"]
            if not -2000 <= received - event <= 30000:
                raise ValueError("stale book or clock drift")
            day = datetime.fromtimestamp(event / 1000, UTC).date().isoformat()
            folder = root / "hyperliquid" / coin / day / str(event)
            commit(folder, raw, [row], received, venue="hyperliquid", symbol=coin,
                   contract="perp", units="USD,base", source=url, interval="snapshot")
        except Exception as exc:
            errors.append(f"{coin}: {exc}")
    return errors
