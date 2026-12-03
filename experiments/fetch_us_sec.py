"""U4a: SEC company ids and industry codes for the big US universe -> a sector for every stock.

    python -m experiments.fetch_us_sec --out data_us --panel data_us/panel_us.parquet \
        --gics data_fundamentals/universe/sectors.csv --user-agent "Your Name you@example.com"

SEC needs a User-Agent with your name and email (or set SEC_USER_AGENT); it goes only to sec.gov, from your machine. About 3,700 small requests
at 7 per second: roughly 10 minutes, resumable (rerun after an interruption).

Steps: (1) company_tickers.json -> data_us/sec/cik_us.csv (symbol, cik); (2) each company's submissions record -> SIC code and description,
appended to data_us/sec/sic.csv as it goes; (3) data_us/sectors_us.csv (symbol, sector, source):
  * a current S&P 500 member keeps its GICS sector from --gics (the file the S&P 500 league used);
  * everyone else gets a sector bucket from the SIC code (APPROXIMATE: SIC is an older, cruder scheme than GICS, so some companies
    land in a neighbouring bucket); SPAC shells and anything without a code are 'unknown'.
Sector names are GICS names so the two sources mix. Used for the sector-neutral label and the within-sector fundamental ranks.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"

# (low, high, sector), first match wins: specific ranges before the broad ones
SIC_RULES = [
    (6798, 6798, "Real Estate"), (6500, 6599, "Real Estate"),
    (6770, 6770, "unknown"),                                            # blank-check (SPAC) shells
    (6000, 6799, "Financials"),
    (4953, 4953, "Industrials"), (4900, 4991, "Utilities"),
    (4610, 4619, "Energy"), (4800, 4899, "Communication Services"),
    (4000, 4799, "Industrials"),
    (1200, 1399, "Energy"), (2900, 2999, "Energy"), (5170, 5179, "Energy"),
    (2830, 2836, "Health Care"), (3820, 3829, "Information Technology"), (3840, 3859, "Health Care"), (8000, 8099, "Health Care"),
    (8731, 8731, "Health Care"), (5047, 5047, "Health Care"), (5122, 5122, "Health Care"),
    (5912, 5912, "Consumer Staples"), (2840, 2844, "Consumer Staples"),
    (2800, 2829, "Materials"), (2850, 2899, "Materials"), (1000, 1199, "Materials"), (1400, 1499, "Materials"),
    (2400, 2499, "Materials"), (2600, 2699, "Materials"), (3200, 3299, "Materials"), (3300, 3399, "Materials"),
    (2700, 2799, "Communication Services"), (7810, 7819, "Communication Services"),
    (3570, 3579, "Information Technology"), (3660, 3699, "Information Technology"), (7370, 7379, "Information Technology"),
    (3700, 3716, "Consumer Discretionary"), (3630, 3639, "Consumer Discretionary"), (3940, 3949, "Consumer Discretionary"),
    (2300, 2399, "Consumer Discretionary"), (2500, 2599, "Consumer Discretionary"), (3000, 3199, "Consumer Discretionary"),
    (3100, 3199, "Consumer Discretionary"), (7000, 7099, "Consumer Discretionary"), (7500, 7599, "Consumer Discretionary"),
    (7900, 7999, "Consumer Discretionary"),
    (100, 999, "Consumer Staples"), (2000, 2199, "Consumer Staples"), (5140, 5149, "Consumer Staples"), (5400, 5499, "Consumer Staples"),
    (5200, 5399, "Consumer Discretionary"), (5500, 5999, "Consumer Discretionary"),
    (1500, 1799, "Industrials"), (3400, 3569, "Industrials"), (3580, 3629, "Industrials"), (3640, 3659, "Industrials"),
    (3717, 3799, "Industrials"), (5000, 5099, "Industrials"), (7300, 7369, "Industrials"), (7380, 7399, "Industrials"),
    (8700, 8799, "Industrials"),
]


def sic_to_sector(sic) -> str:
    try:
        c = int(sic)
    except (TypeError, ValueError):
        return "unknown"
    for lo, hi, sec in SIC_RULES:
        if lo <= c <= hi:
            return sec
    return "unknown"


def parse_company_tickers(data: bytes | str) -> dict[str, int]:
    """SEC's company_tickers.json -> {SYMBOL: cik}. (SEC writes class shares with a dash, like Yahoo.)"""
    js = json.loads(data)
    rows = js.values() if isinstance(js, dict) else js
    return {str(r["ticker"]).upper(): int(r["cik_str"]) for r in rows}


def parse_submissions(data: bytes | str) -> dict:
    js = json.loads(data)
    return dict(sic=str(js.get("sic") or ""), sic_description=str(js.get("sicDescription") or ""), name=str(js.get("name") or ""))


def fetch_sic(client, ciks, path: Path, flush_every: int = 50, say=print) -> pd.DataFrame:
    """Resumable: ciks already in `path` are skipped. client.get(url) -> bytes | None."""
    path = Path(path)
    have = pd.read_csv(path, dtype={"sic": str}, keep_default_na=False) if path.exists() else pd.DataFrame(columns=["cik", "sic", "sic_description", "name"])
    rows = have.to_dict("records")
    done = set(have["cik"].astype(int))
    todo = [c for c in dict.fromkeys(int(c) for c in ciks) if c not in done]
    for k, cik in enumerate(todo, 1):
        data = client.get(SUBMISSIONS_URL.format(cik=cik))
        rows.append(dict(cik=cik, **(parse_submissions(data) if data else dict(sic="", sic_description="", name=""))))
        if k % flush_every == 0 or k == len(todo):
            pd.DataFrame(rows).to_csv(path, index=False)
            say(f"  {k}/{len(todo)} new companies")
    out = pd.DataFrame(rows)
    if len(todo) == 0 and not path.exists():
        out.to_csv(path, index=False)
    return out


def build_sectors(symbols, cik_of: dict, sic: pd.DataFrame, gics: dict | None = None) -> pd.DataFrame:
    by_cik = {int(r.cik): r.sic for r in sic.itertuples()}
    rows = []
    for s in symbols:
        if gics and s in gics:
            rows.append((s, gics[s], "gics"))
        elif s in cik_of and by_cik.get(cik_of[s]):
            rows.append((s, sic_to_sector(by_cik[cik_of[s]]), "sic"))
        else:
            rows.append((s, "unknown", "none"))
    return pd.DataFrame(rows, columns=["symbol", "sector", "source"])


def main():
    from env import fundamentals as fnd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data_us")
    ap.add_argument("--panel", default="data_us/panel_us.parquet")
    ap.add_argument("--gics", default="data_fundamentals/universe/sectors.csv")
    ap.add_argument("--user-agent", default=os.environ.get("SEC_USER_AGENT", ""))
    ap.add_argument("--limit", type=int, default=None, help="only the first N symbols (a test run)")
    a = ap.parse_args()
    if "@" not in a.user_agent:
        raise SystemExit('Give --user-agent "Your Name you@example.com" (or set SEC_USER_AGENT): SEC requires it.')
    out = Path(a.out)
    (out / "sec").mkdir(parents=True, exist_ok=True)
    symbols = sorted(pd.read_parquet(a.panel, columns=[]).index.get_level_values("ticker").unique())
    if a.limit:
        symbols = symbols[: a.limit]
    client = fnd.SecClient(a.user_agent, out / "sec")
    print(f"{len(symbols):,} symbols; fetching SEC's ticker list ...", flush=True)
    cik_of = parse_company_tickers(client.get(TICKERS_URL))
    mine = {s: cik_of[s] for s in symbols if s in cik_of}
    pd.DataFrame(sorted(mine.items()), columns=["symbol", "cik"]).to_csv(out / "sec" / "cik_us.csv", index=False)
    print(f"  {len(mine):,} of {len(symbols):,} symbols have an SEC id; fetching industry codes ...", flush=True)
    sic = fetch_sic(client, mine.values(), out / "sec" / "sic.csv")
    gics = None
    if Path(a.gics).exists():
        g = pd.read_csv(a.gics, keep_default_na=False)
        gics = {str(r.symbol).upper().replace(".", "-"): r.sector for r in g.itertuples() if str(r.sector).strip()}
    sec = build_sectors(symbols, mine, sic, gics)
    sec.to_csv(out / "sectors_us.csv", index=False)
    print(f"\nwrote {out / 'sectors_us.csv'}\n{sec.groupby('source').size().to_string()}\n")
    print(sec.groupby("sector").size().sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
