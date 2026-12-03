"""U4b: SEC fundamentals for the big US universe: download each company's XBRL facts once, keep only the small per-company event table.

    python -m experiments.fetch_us_fundamentals --out data_us --user-agent "Your Name you@example.com" --limit 20     # test run
    python -m experiments.fetch_us_fundamentals --out data_us --user-agent "Your Name you@example.com"                # everything

Needs data_us/sec/cik_us.csv (from fetch_us_sec). For every distinct company id (share classes of one company are fetched once) it downloads
the "companyfacts" file, builds the point-in-time event table (env.fundamentals.events_for_cik, saved as data_us/sec/events/CIK..._lag1_v2.pkl)
and then DELETES the big raw file (several MB each, 5-10 GB in all) unless you pass --keep-raw. Resumable: a company with an event file is skipped.
SEC rules: User-Agent with your name and email (or SEC_USER_AGENT); the client keeps to about 7 requests a second; a 403 stops the run.
Prints how many companies produced usable fundamentals, how many had none (no XBRL facts: trusts, shells, some foreign filers) and how many failed;
rerun the same command to retry the failures.
"""
from __future__ import annotations

import argparse
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from env import fundamentals as fnd


def process_cik(client, sec_dir, cik: int, keep_raw: bool = False, lag_days: int = 1) -> str:
    """-> 'cached' | 'events' | 'none' | 'error'. A SecBlocked (HTTP 403) is NOT swallowed."""
    sec_dir = Path(sec_dir)
    (sec_dir / "events").mkdir(parents=True, exist_ok=True)
    cache = sec_dir / "events" / f"CIK{cik:010d}_lag{lag_days}_v2.pkl"
    if cache.exists():
        return "cached"
    try:
        raw = client.fetch_companyfacts(cik)
        if raw is None:                                        # SEC has no XBRL facts for this company
            pd.to_pickle(None, cache)
            return "none"
        ev = fnd.events_for_cik(sec_dir, cik, lag_days)
        if not keep_raw and Path(raw).exists():
            Path(raw).unlink()
        return "events" if ev is not None else "none"
    except fnd.SecBlocked:
        raise
    except Exception:
        return "error"


def run(client, sec_dir, ciks, workers: int = 3, keep_raw: bool = False, every: int = 100, say=print) -> dict:
    ciks = list(dict.fromkeys(int(c) for c in ciks))
    out = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for k, (c, r) in enumerate(zip(ciks, ex.map(lambda c: process_cik(client, sec_dir, c, keep_raw), ciks)), 1):
            out[c] = r
            if k % every == 0 or k == len(ciks):
                say(f"  {k}/{len(ciks)}  {dict(Counter(out.values()))}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data_us")
    ap.add_argument("--user-agent", default=os.environ.get("SEC_USER_AGENT", ""))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--keep-raw", action="store_true")
    a = ap.parse_args()
    if "@" not in a.user_agent:
        raise SystemExit('Give --user-agent "Your Name you@example.com" (or set SEC_USER_AGENT): SEC requires it.')
    out = Path(a.out)
    ciks = pd.read_csv(out / "sec" / "cik_us.csv")["cik"].astype(int).unique().tolist()
    if a.limit:
        ciks = ciks[: a.limit]
    client = fnd.SecClient(a.user_agent, out / "sec")
    print(f"{len(ciks):,} companies (resumable) ...", flush=True)
    try:
        res = run(client, out / "sec", ciks, a.workers, a.keep_raw)
    except fnd.SecBlocked as e:
        raise SystemExit(f"{e}\nStopped. Wait a while before trying again.")
    c = Counter(res.values())
    print(f"\ndone: {dict(c)}")
    print(f"{c['events'] + c['cached']:,} companies have fundamentals, {c['none']:,} have none, {c['error']:,} failed (rerun to retry).")


if __name__ == "__main__":
    main()
