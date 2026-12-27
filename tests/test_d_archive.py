import os
import shutil
from multiprocessing import get_context
from unittest.mock import Mock

import pytest
import requests

from ml_bot import d_archive as archive

ROWS = [{"event_ms": 100, "end_ms": 200, "close": 42.0}]


def interrupted(folder):
    archive.pq.write_table = lambda *a, **kw: os._exit(17)
    archive.commit(folder, b"second", ROWS, 300)


def test_restart_replay_revision_and_restore(tmp_path):
    folder = tmp_path / "private"
    first = archive.commit(folder, b"first", ROWS, 250)
    child = get_context("spawn").Process(target=interrupted, args=(folder,))
    child.start()
    child.join(15)
    assert child.exitcode == 17
    assert archive.versions(folder) == [first]
    assert archive.commit(folder, b"first", ROWS, 270) == first
    changed = [dict(ROWS[0], close=43.)]
    second = archive.commit(folder, b"second", changed, 310)
    assert archive.commit(folder, b"second", changed, 320) == second
    assert archive.versions(folder, 309) == [first]
    assert archive.read_snapshot(first)[0]["close"] == 42.
    assert archive.read_snapshot(second)[0]["close"] == 43.
    assert len(archive.versions(folder)) == 2
    backup = shutil.copytree(folder, tmp_path / "restore")
    assert archive.read_snapshot(archive.versions(backup)[-1]) == archive.read_snapshot(second)
    (second / "raw").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        archive.read_snapshot(second)


def test_throttling_and_outage(monkeypatch):
    session = Mock()
    limited = Mock(status_code=429, headers={"Retry-After": "7"})
    session.request.side_effect = [limited, requests.Timeout(), Mock(status_code=200, content=b"ok")]
    sleeps = []
    monkeypatch.setattr(archive.time, "sleep", sleeps.append)
    assert archive.fetch(session, "https://example.invalid")[0] == b"ok"
    assert sleeps[0] >= 7 and sleeps[1] >= 2
    session.request.side_effect = requests.ConnectionError()
    with pytest.raises(requests.ConnectionError):
        archive.fetch(session, "https://example.invalid")
    assert session.request.call_count == 7


def test_reject_bad_checksum(monkeypatch):
    monkeypatch.setattr(archive, "fetch", lambda *args: (b"broken", 100))
    with pytest.raises(ValueError, match="checksum"):
        archive.download(None, "spot", "BTCUSDT", "2026-01-01")


def test_asof_numeric_order_and_wrong_partition_name(tmp_path):
    first = archive.commit(tmp_path, b"prior", ROWS, 999)
    second = archive.commit(tmp_path, b"later", ROWS, 1000)
    assert archive.versions(tmp_path, 998) == []
    assert archive.versions(tmp_path) == [first, second]
    moved = second.rename(tmp_path / "1001")
    with pytest.raises(ValueError, match="identity"):
        archive.read_snapshot(moved)


def test_repair_corrupt_latest_and_inclusive_boundary(tmp_path):
    first = archive.commit(tmp_path, b"prior", ROWS, 500)
    bad = archive.commit(tmp_path, b"new", ROWS, 600)
    (bad / "rows.parquet").write_bytes(b"broken")
    repaired = archive.commit(tmp_path, b"new", ROWS, 700)
    assert archive.versions(tmp_path, 700) == [first, repaired]
    assert list(tmp_path.glob(".corrupt-600-*"))
    assert archive.read_snapshot(repaired)[0]["received_ms"] == 700


def test_book_asof_uses_receipt(tmp_path):
    archive.commit(tmp_path / "100", b"book", ROWS, 300)
    assert not list(archive.book_day(tmp_path, 299))
    assert len(list(archive.book_day(tmp_path, 300))) == 1


def test_book_stream_isolation_and_stale_rejection(tmp_path, monkeypatch):
    import json

    def fetch(session, url, body):
        coin = body["coin"]
        return json.dumps({"coin": coin, "time": 100000, "levels": [
            [{"px": "2", "sz": "1"}], [{"px": "3", "sz": "1"}]]}).encode(), (
                130001 if coin == "BTC" else 100001)

    monkeypatch.setattr(archive, "fetch", fetch)
    errors = archive.books(tmp_path, None)
    assert len(errors) == 1 and "BTC: stale book" in errors[0]
    assert not (tmp_path / "hyperliquid/BTC").exists()
    folder = tmp_path / "hyperliquid/ETH/1970-01-01"
    assert len(list(archive.book_day(folder, 100001))) == 1
