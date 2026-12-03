"""Trading cost and size limits that depend on how liquid a stock is (for the big US universe).

A flat 10 bps is fair for a large cap and far too kind for a thin stock. With a Liquidity object an Account charges, per fill,
    cost = half-spread by liquidity tier + impact,   impact = impact_bps * sqrt(order value / typical daily dollar volume)  (capped)
and limits any single day's order in a stock to `participation` (default 5%) of its typical daily dollar volume; a bigger order is filled
only up to that limit (a buy that cannot fill one share is rejected; a sell fills partly and the policy tries again on the next days).
"Typical daily dollar volume" = the 60-day median, as of the last day on or before the trade date (point-in-time: no future data).

Tiers (median dollars traded per day -> half-spread): >= $50M 2 bps, >= $10M 5 bps, >= $3M 10 bps, below that 20 bps.
These are rough, conservative-leaning textbook numbers, not measurements of the Investopedia game (which charges no commission and fills at
its own delayed quote); they stop the simulation from pretending that a $2 stock trades like Apple.
Account(..., liquidity=None) keeps the old flat-cost behaviour exactly.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

TIERS = ((50e6, 2.0), (10e6, 5.0), (3e6, 10.0), (0.0, 20.0))        # (min median dollar volume, half-spread in bps)


class Liquidity:
    def __init__(self, dollar_volume: pd.DataFrame, participation: float = 0.05, impact_bps: float = 10.0, cap_bps: float = 100.0,
                 unknown_bps: float = 30.0, tiers=TIERS):
        self.index = pd.DatetimeIndex(dollar_volume.index)
        self.cols = {str(c).upper(): i for i, c in enumerate(dollar_volume.columns)}
        self.vals = dollar_volume.to_numpy(float)
        self.participation, self.impact_bps, self.cap_bps, self.unknown_bps, self.tiers = participation, impact_bps, cap_bps, unknown_bps, tiers

    def dv(self, date, ticker) -> float | None:
        """Median daily dollar volume known on or before `date` (the last non-missing value), else None."""
        j = self.cols.get(str(ticker).upper())
        if j is None:
            return None
        pos = self.index.searchsorted(pd.Timestamp(date), side="right") - 1
        if pos < 0:
            return None
        col = self.vals[: pos + 1, j]
        ok = np.flatnonzero(np.isfinite(col))
        return float(col[ok[-1]]) if len(ok) else None

    def cost(self, date, ticker, value: float) -> float:
        """Fraction of the traded value."""
        d = self.dv(date, ticker)
        if d is None or d <= 0:
            return self.unknown_bps / 1e4
        spread = next(b for lo, b in self.tiers if d >= lo)
        impact = min(self.cap_bps, self.impact_bps * math.sqrt(max(value, 0.0) / d))
        return (spread + impact) / 1e4

    def max_value(self, date, ticker) -> float | None:
        """Most that may be bought or sold in this stock on this day (None = no limit known)."""
        d = self.dv(date, ticker)
        return None if d is None else self.participation * d
