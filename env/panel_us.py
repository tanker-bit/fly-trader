"""Panel builder for the big US universe (thousands of stocks), in date chunks so it fits in memory.

Same price features as env.features.stock_features (13 ranked features), computed per chunk of dates with a history buffer before and a
look-ahead buffer after (labels only), so the result equals one big build. A stock has a row on a day only if it is `member` that day
(point-in-time tradable, optionally the `top` most liquid) and all 13 features exist. Labels are built from the FULL price table, so a stock
that stops being tradable inside the window still gets its label:
    fwd_ret (next day), fwd_excess, fwd_ret_5, fwd_ret_21, fwd_excess_21, fwd_ret_63
(excess = minus that day's mean over the day's members). Everything is stored as float32.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from env.features import forward_return, stock_features

BEFORE, AFTER = 300, 70          # trading days of history for the features / of future for the labels (63 + slack)
HORIZONS = (5, 21, 63)


def top_by(member: pd.DataFrame, score: pd.DataFrame, n: int) -> pd.DataFrame:
    """Keep, on each day, the n members with the highest score (ties by column order). Days with fewer than n members keep all."""
    s = score.reindex(index=member.index, columns=member.columns).where(member)
    rank = s.rank(axis=1, ascending=False, method="first")
    return member & (rank <= n)


def build_us_panel(close: pd.DataFrame, volume: pd.DataFrame, member: pd.DataFrame, chunk_days: int = 252, verbose: bool = False) -> pd.DataFrame:
    close, volume = close.sort_index(), volume.reindex_like(close)
    member = member.reindex(index=close.index, columns=close.columns).fillna(False).astype(bool)
    dates, tickers = close.index, np.asarray(close.columns)
    parts = []
    for c0 in range(0, len(dates), chunk_days):
        c1 = min(c0 + chunk_days, len(dates))
        lo, hi = max(0, c0 - BEFORE), min(len(dates), c1 + AFTER)
        cl, vo, mem = close.iloc[lo:hi], volume.iloc[lo:hi], member.iloc[lo:hi]
        feats = stock_features(cl, vo, mem)
        ff = cl.ffill(limit=3)
        labels = {"fwd_ret": forward_return(cl)}
        for h in HORIZONS:
            labels[f"fwd_ret_{h}"] = ff.shift(-h) / ff - 1.0
        mean_of = lambda r: r.sub(r.where(mem).mean(axis=1), axis=0)
        labels["fwd_excess"] = mean_of(labels["fwd_ret"])
        labels["fwd_excess_21"] = mean_of(labels["fwd_ret_21"])
        sl = slice(c0 - lo, c1 - lo)
        ok = mem.iloc[sl].to_numpy()
        for f in feats.values():
            ok = ok & f.iloc[sl].notna().to_numpy()
        di, ti = np.nonzero(ok)
        if not len(di):
            continue
        cols = {k: v.iloc[sl].to_numpy()[di, ti].astype(np.float32) for k, v in feats.items()}
        cols.update({k: v.iloc[sl].to_numpy()[di, ti].astype(np.float32) for k, v in labels.items()})
        idx = pd.MultiIndex.from_arrays([dates[c0:c1][di], tickers[ti]], names=["date", "ticker"])
        parts.append(pd.DataFrame(cols, index=idx))
        if verbose:
            print(f"  {dates[c0].date()} .. {dates[c1 - 1].date()}: {len(di):,} rows", flush=True)
    return pd.concat(parts) if parts else pd.DataFrame()
