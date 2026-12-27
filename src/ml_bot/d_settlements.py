"""Archive signed, realized Binance USD-M funding settlements for closed months."""
import argparse
from datetime import UTC, datetime

import requests

from .d_archive import ROOT, SYMBOLS, commit, digest, fetch, read_snapshot, versions
from .d_collect import report


def month_index(month):
    parsed = datetime.strptime(month, "%Y-%m")
    if parsed.strftime("%Y-%m") != month:
        raise ValueError("expected YYYY-MM")
    return parsed.year * 12 + parsed.month - 1


def months(start, end):
    first, last = month_index(start), month_index(end)
    if not first <= last < month_index(datetime.now(UTC).strftime("%Y-%m")):
        raise ValueError("expected ascending, closed UTC months")
    for index in range(first, last + 1):
        yield f"{index//12:04d}-{index%12+1:02d}"


def download_funding(session, symbol, month):
    url = ("https://data.binance.vision/data/futures/um/monthly/fundingRate/"
           f"{symbol}/{symbol}-fundingRate-{month}.zip")
    checksum, _ = fetch(session, url + ".CHECKSUM")
    raw, received = fetch(session, url)
    if digest(raw) != checksum.decode().split()[0].lower():
        raise ValueError("funding checksum mismatch")
    return raw, received, url


def settlements(root, session, month, mode):
    from .d_funding import funding_coverage, parse_funding
    for symbol in SYMBOLS:
        folder = root / "binance" / symbol / "funding" / month
        rows, error, receipt = [], "", ""
        try:
            if mode == "refresh" or (mode == "backfill" and not versions(folder)):
                raw, received, url = download_funding(session, symbol, month)
                parsed = parse_funding(raw, month)
                commit(folder, raw, parsed, received, source=url, venue="binance",
                       symbol=symbol, contract="USD-M", units="fraction", interval="settlement")
            snapshots = versions(folder)
            if not snapshots:
                raise ValueError("no funding snapshot")
            rows = read_snapshot(snapshots[-1])
            receipt = snapshots[-1].name
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        yield dict(month=month, symbol=symbol, **funding_coverage(rows, month),
                   received_ms=receipt, error=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["audit", "backfill", "refresh"])
    parser.add_argument("start")
    parser.add_argument("end", nargs="?")
    args = parser.parse_args()
    end = args.end or args.start
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with requests.Session() as session:
        records = [r for m in months(args.start, end)
                   for r in settlements(ROOT, session, m, args.mode)]
    return int(report(ROOT, records, ROOT / f"funding-{args.start}-{end}.csv"))


if __name__ == "__main__":
    raise SystemExit(main())
