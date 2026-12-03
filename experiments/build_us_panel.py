"""U3: build the panel for the big US universe.

    python -m experiments.build_us_panel --out data_us --top 2000

Needs data_us/universe_us.csv and data_us/prices/ (U1, U2). Applies the liquidity rule again with the same defaults as fetch_us_prices, keeps
on each day the --top most liquid tradable stocks (by trailing 60-day median dollar volume; 0 = all of them), computes the 13 ranked price
features among those stocks, and writes <out>/panel_us.parquet (float32) with the labels fwd_ret, fwd_excess, fwd_ret_5, fwd_ret_21,
fwd_excess_21, fwd_ret_63. Fundamentals are NOT in it yet (U4). Needs about 4 GB of memory; --chunk makes each step smaller.
Survivorship: only names that trade today exist in the price files, so early years are thinner and more flattering than the real market.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from env import data_us
from env.panel_us import build_us_panel, top_by
from experiments.fetch_us_prices import liquidity


def per_year(panel: pd.DataFrame) -> pd.DataFrame:
    d = panel.index.to_frame(index=False)
    y = d["date"].dt.year
    g = d.groupby(y).agg(rows=("ticker", "size"), stocks=("ticker", "nunique"))
    g["avg_per_day"] = (g["rows"] / d.groupby(y)["date"].nunique()).round(0)
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data_us")
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--top", type=int, default=2000, help="most liquid stocks kept per day (0 = all tradable ones)")
    ap.add_argument("--chunk", type=int, default=252, help="trading days per step")
    ap.add_argument("--min-price", type=float, default=2.0)
    ap.add_argument("--min-dollar-volume", type=float, default=1e6)
    a = ap.parse_args()
    out = Path(a.out)
    uni = pd.read_csv(out / "universe_us.csv", keep_default_na=False)
    symbols = [s for s in uni.loc[~uni["etf"].astype(str).str.lower().eq("true"), "symbol"]]
    print("loading prices ...", flush=True)
    adj, _, vol, _ = data_us.load_prices(symbols, out / "prices", a.start)
    print(f"  {adj.shape[1]:,} stocks, {adj.shape[0]:,} dates; working out who was tradable ...", flush=True)
    tradable, _, dv = liquidity(out / "prices", list(adj.columns), a.start, a.min_price, a.min_dollar_volume, return_dv=True)
    member = tradable.reindex(index=adj.index, columns=adj.columns).fillna(False)
    if a.top:
        member = top_by(member, dv, a.top)
    print("building the panel in chunks ...", flush=True)
    panel = build_us_panel(adj, vol, member, a.chunk, verbose=True)
    path = out / "panel_us.parquet"
    panel.to_parquet(path)
    print("\nstocks in the panel per year:")
    print(per_year(panel).to_string())
    print(f"\nwrote {path}: {len(panel):,} rows, {panel.index.get_level_values('date').nunique():,} dates, "
          f"{panel.index.get_level_values('ticker').nunique():,} tickers, {path.stat().st_size / 1e6:,.0f} MB")


if __name__ == "__main__":
    main()
