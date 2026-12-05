"""Which ETFs and ETNs are leveraged, judged from the exchange's listing name.

The fly may buy any ETF the game offers except leveraged ones (inverse and volatility funds are allowed when unleveraged).
Names are the only information we have for thousands of funds, so the rules lean towards blocking: a fund with no name is
treated as leveraged. A leveraged fund whose name gives no hint would get through; add it to EXTRA_LEVERAGED when found.
"""
from __future__ import annotations

import csv
import re

# Known leveraged tickers, blocked whatever their name says.
LEVERAGED_ETFS = frozenset({
    "SDS", "QID", "DXD", "SPXU", "SPXS", "SQQQ", "SDOW", "TZA", "SRTY", "SOXS", "FAZ", "SKF", "TBT", "TMV",
    "SSO", "QLD", "UWM", "UDOW", "SPXL", "UPRO", "TQQQ", "TNA", "SOXL", "FAS", "ERX", "LABU", "TMF", "UGL", "NUGT", "JNUG",
    "UVXY", "UVIX",
})
EXTRA_LEVERAGED = frozenset({"UPAR"})

_NOT_LEVERAGE = re.compile(r"leverage shares|leveraged loan", re.I)          # a brand name, and a kind of bank loan
_MULTIPLE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s?[x×?](?![a-z])", re.I)
_PATTERNS = tuple(re.compile(p, re.I) for p in (
    r"leverag",
    r"\bultrapro\b",
    r"\bproshares\b.*\bultra(short)?\b",                                      # "ProShares Ultra...", not "Ultra Short Bond" funds
    r"\b[23]00%",
    r"100%.*(&|\band\b).*100%",
    r"return stacked",
    r"wisdomtree.*\befficient\b",
    r"yieldboost",                                                            # option income written on leveraged funds
    r"microsectors.*(?<!\d)-?3(?!\d)",
))


def is_leveraged(symbol: str, name: str) -> bool:
    sym = str(symbol).strip().upper()
    if sym in LEVERAGED_ETFS or sym in EXTRA_LEVERAGED:
        return True
    text = _NOT_LEVERAGE.sub(" ", str(name or "")).strip()
    if not str(name or "").strip():
        return True
    if any(float(m) > 1 for m in _MULTIPLE.findall(text)):
        return True
    return any(p.search(text) for p in _PATTERNS)


def split_etfs(universe_csv) -> tuple[list[str], list[str]]:
    """(allowed, blocked) ETF symbols from data_us/universe_us.csv (columns symbol, name, etf)."""
    allowed, blocked = [], []
    with open(universe_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["etf"].strip().lower() != "true":
                continue
            sym = row["symbol"].strip().upper()
            (blocked if is_leveraged(sym, row["name"]) else allowed).append(sym)
    return sorted(allowed), sorted(blocked)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Show which listed ETFs count as leveraged.")
    ap.add_argument("--universe", default="data_us/universe_us.csv")
    a = ap.parse_args()
    allowed, blocked = split_etfs(a.universe)
    print(f"ETFs allowed: {len(allowed):,}   blocked as leveraged: {len(blocked):,}")


if __name__ == "__main__":
    main()
