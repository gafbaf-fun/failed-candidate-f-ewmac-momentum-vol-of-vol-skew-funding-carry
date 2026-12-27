from io import BytesIO
from zipfile import ZipFile

import pytest

from ml_bot.d_collect import verify_half_hours


@pytest.mark.parametrize("scale", [1, 1000])
def test_independent_half_hour_reference(scale):
    start = 1796774400000
    rows = [dict(event_ms=start+i*300000, open=2, high=4, low=1, close=3,
                 volume=5, taker_buy=2) for i in range(288)]
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr("bars.csv", "".join(
            f"{(start+i*1800000)*scale},2,4,1,3,30,0,0,0,12,0,0\n" for i in range(48)))
    verify_half_hours(rows, stream.getvalue(), "2026-12-09")
    rows[-1]["taker_buy"] = 1
    with pytest.raises(ValueError, match="mismatch"):
        verify_half_hours(rows, stream.getvalue(), "2026-12-09")


def test_reconcile_catches_skipped_month_without_retrying_daily(tmp_path, monkeypatch):
    from datetime import date
    from ml_bot import d_collect as dc, d_settlements as ds

    monkeypatch.setattr(dc, "ROOT", tmp_path)
    monkeypatch.setattr(dc, "collect_day", lambda *a, **kw: [dict(complete=True, error="")])
    for symbol in dc.SYMBOLS:
        (tmp_path / "binance" / symbol / "funding" / "2024-01" / "100").mkdir(parents=True)
    calls = []
    def fake(root, session, month, mode):
        calls.append((month, mode))
        return [dict(complete=False, error="unpublished")]
    monkeypatch.setattr(ds, "settlements", fake)
    assert not dc.reconcile(date(2024, 4, 1))
    assert calls == [("2024-02", "refresh"), ("2024-03", "refresh")]


def test_second_watcher_rejected(tmp_path, monkeypatch):
    import fcntl
    import sys
    from ml_bot import d_collect as dc
    monkeypatch.setattr(dc, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["collector", "watch"])
    monkeypatch.setattr(dc, "watch", lambda session: pytest.fail("duplicate watcher"))
    with (tmp_path / ".watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(SystemExit) as err:
            dc.main()
        assert err.value.code == 2
    assert not (tmp_path / "watch.pid").exists()
