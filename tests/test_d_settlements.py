import pytest
from ml_bot import d_settlements as ds


def test_month_range():
    assert list(ds.months("2022-11", "2023-02")) == ["2022-11", "2022-12", "2023-01", "2023-02"]
    for start, end in [("2023-12", "2023-01"), ("2023-1", "2023-02"), ("2999-01", "2999-01")]:
        with pytest.raises(ValueError):
            list(ds.months(start, end))


def test_bad_hash(monkeypatch):
    monkeypatch.setattr(ds, "fetch", lambda *args: (b"bad", 99))
    with pytest.raises(ValueError, match="checksum"):
        ds.download_funding(None, "ETHUSDT", "2022-12")


def test_snapshot_resume_and_audit(tmp_path, monkeypatch):
    import io
    import zipfile
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        z.writestr("example.csv", "1793491200001,8,-0.0001\n")
    calls = []
    def download(session, symbol, month):
        calls.append(symbol)
        return stream.getvalue(), 1800000000000, "test"
    monkeypatch.setattr(ds, "download_funding", download)
    for mode in ("backfill", "backfill", "audit"):
        rows = list(ds.settlements(tmp_path, None, "2026-11", mode))
        assert all(r["observed"] == 1 and r["missing"] == 89 and not r["error"] for r in rows)
    assert len(calls) == 2
