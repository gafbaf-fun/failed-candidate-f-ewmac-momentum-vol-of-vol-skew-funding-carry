"""Read-only Candidate D collection and coverage reporting."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import io
import math
import os
import sys
import tempfile
import time
from datetime import UTC, date, datetime, timedelta
from zipfile import ZipFile

import requests

from .d_archive import ROOT, SYMBOLS, books, commit, download, read_snapshot, versions, sync_directory


def verify_half_hours(rows, raw, day):
    start = int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp()) * 1000
    bars = {r["event_ms"]: r for r in rows}
    seen = set()
    with ZipFile(io.BytesIO(raw)) as archive:
        name, = archive.namelist()
        for fields in csv.reader(io.StringIO(archive.read(name).decode())):
            if fields[0] == "open_time":
                continue
            stamp = int(fields[0])
            if stamp >= 10**15:
                stamp //= 1000
            if stamp in seen or not 0 <= stamp-start < 86400000 or (stamp-start) % 1800000:
                raise ValueError("bad 30m timestamp")
            seen.add(stamp)
            group = [bars[stamp+i*300000] for i in range(6)]
            agg = [group[0]["open"], max(r["high"] for r in group),
                   min(r["low"] for r in group), group[-1]["close"],
                   sum(r["volume"] for r in group), sum(r["taker_buy"] for r in group)]
            if not all(math.isclose(x, float(fields[j]), rel_tol=1e-10, abs_tol=1e-8)
                       for x, j in zip(agg, (1, 2, 3, 4, 5, 9))):
                raise ValueError(f"30m mismatch at {stamp}")
    if len(seen) != 48:
        raise ValueError("incomplete 30m reference")


def collect_day(root, session, day, refresh=False, offline=False):
    from .d_binance import parse_zip
    from .d_coverage import coverage
    for symbol in SYMBOLS:
        for kind in ("spot", "perp", "metrics"):
            folder = root / "binance" / symbol / kind / day
            rows, error, audit = [], "", "n/a" if kind == "metrics" else "unchecked"
            main_id = ref_id = ""
            try:
                prior = versions(folder)
                if not offline and (refresh or not prior):
                    raw, received, url = download(session, kind, symbol, day)
                    parsed = parse_zip(raw, kind, symbol, day)
                    commit(folder, raw, parsed, received, source=url, venue="binance",
                           interval="5m", symbol=symbol, contract="spot" if kind=="spot" else "USD-M",
                           units="base" if kind=="metrics" else "USDT,base")
                if not versions(folder):
                    raise ValueError("missing main snapshot")
                main = versions(folder)[-1]
                rows = read_snapshot(main)
                main_id = main.name
                if kind != "metrics" and len(rows) == 288:
                    ref = folder / "reference"
                    if not offline and (refresh or not versions(ref)):
                        raw, received, url = download(session, kind, symbol, day, "30m")
                        commit(ref, raw, [{"event_ms": rows[0]["event_ms"], "end_ms": rows[-1]["end_ms"]}],
                               received, source=url, interval="30m", symbol=symbol, role="reference only")
                    if not versions(ref):
                        raise ValueError("missing 30m reference")
                    path = versions(ref)[-1]
                    read_snapshot(path)
                    ref_id = path.name
                    audit = "failed"
                    verify_half_hours(rows, (path / "raw").read_bytes(), day)
                    audit = "pass"
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            yield dict(day=day, symbol=symbol, stream=kind, **coverage(rows, day),
                       audit_30m=audit, received_ms=main_id, reference_ms=ref_id, error=error)


def report(root, records, target):
    if not records:
        raise ValueError("empty coverage report")
    with tempfile.TemporaryDirectory(dir=root) as staging:
        path = os.path.join(staging, "coverage.csv")
        with open(path, "w", newline="") as tmp:
            os.fchmod(tmp.fileno(), 0o600)
            writer = csv.DictWriter(tmp, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(path, target)
        sync_directory(root)
    failed = [r for r in records if r["error"] or not r["complete"]]
    print(f"{target}  {len(records)-len(failed)}/{len(records)} passed", flush=True)
    for row in failed:
        print(row, file=sys.stderr)
    return bool(failed)


def reconcile(today):
    with requests.Session() as session:
        records = [row for i in (3, 2, 1) for row in collect_day(
            ROOT, session, str(today-timedelta(days=i)), refresh=True)]
        daily_failed = report(ROOT, records, ROOT / "recent.csv")
        from .d_settlements import settlements, months
        latest = (today.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
        existing = [p.name for symbol in SYMBOLS
                    for p in (ROOT / "binance" / symbol / "funding").glob("????-??")
                    if p.is_dir() and p.name <= latest]
        funding = []
        for month in months(min(existing, default=latest), latest):
            if month != latest and all(versions(ROOT / "binance" / symbol / "funding" / month)
                                       for symbol in SYMBOLS):
                continue
            funding.extend(settlements(ROOT, session, month, "refresh"))
        report(ROOT, funding, ROOT / "recent-funding.csv")
        return daily_failed


def watch(session):
    """Sample books independently of slow daily ZIP retrieval."""
    next_attempt = 0
    retry_hours = 1
    job = None
    with ThreadPoolExecutor(max_workers=1) as worker:
        while True:
            for error in books(ROOT, session):
                print(error, file=sys.stderr, flush=True)
            now = datetime.now(UTC)
            if job and job.done():
                try:
                    failed = job.result()
                except Exception as exc:
                    print(exc, file=sys.stderr, flush=True)
                    failed = True
                job = None
                next_attempt = time.time()+3600*retry_hours if failed else (
                    now.replace(hour=6, minute=0, second=0)+timedelta(days=1)).timestamp()
                retry_hours = min(8, retry_hours * 2) if failed else 1
            if not job and now.hour >= 6 and time.time() >= next_attempt:
                job = worker.submit(reconcile, now.date())
            time.sleep(300 - (time.time()-10) % 300)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["backfill", "audit", "books", "watch"])
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with requests.Session() as session:
        if args.action == "watch":
            with (ROOT / ".watch.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    parser.error("a public archive watcher is already active")
                (ROOT / "watch.pid").write_text(f"{os.getpid()}\n")
                return watch(session)
        if args.action == "books":
            errors = books(ROOT, session)
            for error in errors:
                print(error, file=sys.stderr)
            return int(bool(errors))
        start, end = args.start, args.end or args.start
        if not start or not start <= end < datetime.now(UTC).date():
            parser.error("supply --start and optional --end for closed UTC days")
        records = [row for i in range((end-start).days+1) for row in collect_day(
            ROOT, session, str(start+timedelta(days=i)), args.refresh, args.action=="audit")]
        return int(report(ROOT, records, ROOT / f"coverage-{start}-{end}.csv"))


if __name__ == "__main__":
    raise SystemExit(main())
