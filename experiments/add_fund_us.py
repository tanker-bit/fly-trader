"""U4c: add the SEC fundamentals to the big US panel (21 + 10 new columns), without changing a single existing column.

    python -m experiments.add_fund_us --out data_us

Needs data_us/panel_us.parquet (U3), data_us/sectors_us.csv and data_us/sec/cik_us.csv (U4a), the event files in data_us/sec/events (U4b) and
the price files (for market values). Writes data_us/panel_us_fund.parquet (float32) = panel_us plus
  * the 11 original fundamentals (earnings_yield ... days_since_filing), each ranked 0-100% among that day's stocks, scaled to [-1, 1]
    (same rule as the S&P 500 hybrid panel); unknown values are 0 (the middle) and `fund_known` in [-1, 1] says how many of the 11 are real;
  * the 9 richer ones (s_gp_to_assets ... s_buyback_yield), each ranked WITHIN the stock's sector that day (sectors with fewer than 6 stocks that
    day: unknown = 0) and `fund2_known` in [-1, 1].
Everything is point-in-time (filing date + 1 day), as in the S&P 500 pipeline. Prints how often each feature is really known, by year.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from env import fundamentals as fnd
from env.features import FUND_FEATURES, MIN_STOCKS_PER_DAY
from experiments.add_fund_v2 import NEW, coverage


def group_rank(values: np.ndarray, keys: np.ndarray, min_count: int) -> np.ndarray:
    """Rank in [-1, 1] of each value among the non-missing values with the same key (ties share the average rank); NaN if the group has
    fewer than min_count known values or the value itself is missing."""
    s = pd.Series(values)
    g = s.groupby(keys)
    r = g.rank(pct=True) * 2.0 - 1.0
    cnt = g.transform("count")
    return r.where(cnt >= min_count).to_numpy(dtype=np.float32)


def raw_on_rows(panel_index: pd.MultiIndex, events_of, close_split, splits, names) -> dict[str, np.ndarray]:
    """Align every company's events to its panel rows -> {metric: float32 array over the panel's rows (NaN = unknown)}."""
    dates = pd.DatetimeIndex(sorted(panel_index.get_level_values("date").unique()))
    rd = dates.get_indexer(panel_index.get_level_values("date"))
    tick = panel_index.get_level_values("ticker")
    out = {m: np.full(len(panel_index), np.nan, np.float32) for m in names}
    order = np.argsort(tick.to_numpy(), kind="stable")
    sorted_t = tick.to_numpy()[order]
    bounds = np.flatnonzero(np.r_[True, sorted_t[1:] != sorted_t[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        t = sorted_t[a]
        ev = events_of(t)
        if ev is None or len(ev) == 0 or t not in close_split.columns:
            continue
        rows = order[a:b]
        res = fnd.align_metrics(ev, dates, close_split[t], splits.get(t) if hasattr(splits, "get") else None, extended=True)
        for m in names:
            out[m][rows] = np.asarray(res[m], dtype=np.float32)[rd[rows]]
    return out


def add_fund_us(panel: pd.DataFrame, events_of, close_split, splits, sector: dict, min_group: int = 6) -> pd.DataFrame:
    idx = panel.index
    raw = raw_on_rows(idx, events_of, close_split, splits, list(FUND_FEATURES) + list(NEW))
    date_codes = pd.factorize(idx.get_level_values("date"))[0]
    sec = pd.Series(idx.get_level_values("ticker")).map(lambda t: sector.get(t, "unknown")).to_numpy()
    sec_codes = pd.factorize(sec)[0]
    skey = date_codes.astype(np.int64) * (sec_codes.max() + 1) + sec_codes
    out = panel.copy()
    known = np.zeros(len(panel), np.float32)
    for m in FUND_FEATURES:
        v = raw[m].astype(np.float64)
        v[~np.isfinite(v)] = np.nan
        r = group_rank(v, date_codes, MIN_STOCKS_PER_DAY)
        known += np.isfinite(r)
        out[m] = np.nan_to_num(r, nan=0.0).astype(np.float32)
    out["fund_known"] = (known / len(FUND_FEATURES) * 2.0 - 1.0).astype(np.float32)
    known2 = np.zeros(len(panel), np.float32)
    for m in NEW:
        v = raw[m].astype(np.float64)
        v[~np.isfinite(v)] = np.nan
        r = group_rank(v, skey, min_group)
        known2 += np.isfinite(r)
        out[f"s_{m}"] = np.nan_to_num(r, nan=0.0).astype(np.float32)
    out["fund2_known"] = (known2 / len(NEW) * 2.0 - 1.0).astype(np.float32)
    return out


def main():
    from env import data_us
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data_us")
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--lag-days", type=int, default=1)
    ap.add_argument("--min-group", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out)
    print("loading the panel ...", flush=True)
    panel = pd.read_parquet(out / "panel_us.parquet")
    symbols = sorted(panel.index.get_level_values("ticker").unique())
    print(f"  {len(panel):,} rows, {len(symbols):,} stocks; loading prices ...", flush=True)
    _, cs, _, spl = data_us.load_prices(symbols, out / "prices", a.start)
    cik = pd.read_csv(out / "sec" / "cik_us.csv").set_index("symbol")["cik"].astype(int).to_dict()
    sec = pd.read_csv(out / "sectors_us.csv", keep_default_na=False).set_index("symbol")["sector"].to_dict()
    cache = {}

    def events_of(t):
        c = cik.get(t)
        if c is None:
            return None
        if c not in cache:
            f = out / "sec" / "events" / f"CIK{c:010d}_lag{a.lag_days}_v2.pkl"
            cache[c] = pd.read_pickle(f) if f.exists() else None
        return cache[c]

    print("aligning fundamentals and ranking (a few minutes) ...", flush=True)
    res = add_fund_us(panel, events_of, cs, spl, sec, a.min_group)
    path = out / "panel_us_fund.parquet"
    res.to_parquet(path)
    print("\nshare of rows where each new feature is really known, by year:\n")
    print(coverage(res))
    yk = res["fund_known"].groupby(res.index.get_level_values("date").year).apply(lambda x: float((x > -1).mean()))
    print("\nshare of rows with at least one of the 11 original fundamentals known, by year:")
    print((yk * 100).round(0).astype(int).astype(str).add("%").to_string())
    print(f"\nwrote {path}: {len(res):,} rows, {res.shape[1]} columns, {path.stat().st_size / 1e6:,.0f} MB")


if __name__ == "__main__":
    main()
