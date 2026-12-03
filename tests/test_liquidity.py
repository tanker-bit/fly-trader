"""Run: python -m pytest tests/test_liquidity.py -q"""
import math

import numpy as np
import pandas as pd

from accounts.account import Account
from accounts.instruments import Universe
from accounts.liquidity import Liquidity
from accounts.sim import run_account


def dvframe():
    idx = pd.bdate_range("2024-01-01", periods=10)
    return pd.DataFrame({"BIG": 200e6, "MID": 12e6, "THIN": 1.5e6, "LATE": [np.nan] * 5 + [4e6] * 5}, index=idx)


def test_cost_tiers_impact_and_unknowns():
    L = Liquidity(dvframe())
    d = pd.Timestamp("2024-01-09")
    assert math.isclose(L.cost(d, "BIG", 0.0), 2e-4) and math.isclose(L.cost(d, "MID", 0.0), 5e-4) and math.isclose(L.cost(d, "THIN", 0.0), 20e-4)
    assert math.isclose(L.cost(d, "THIN", 15_000), (20 + 10 * math.sqrt(15_000 / 1.5e6)) / 1e4)           # impact grows with size
    assert L.cost(d, "THIN", 1e12) <= (20 + 100) / 1e4 + 1e-12                                              # and is capped
    assert math.isclose(L.cost(d, "NOPE", 1000), 30e-4)
    assert math.isclose(L.max_value(d, "THIN"), 0.05 * 1.5e6) and L.max_value(d, "NOPE") is None


def test_lookup_is_point_in_time():
    L = Liquidity(dvframe())
    assert L.dv("2024-01-03", "LATE") is None                       # the first value only exists from day 6
    assert L.dv("2024-01-08", "LATE") == 4e6
    assert L.dv("2023-12-01", "BIG") is None


def test_buy_is_clipped_to_the_volume_limit_and_charged_the_liquidity_cost():
    a = Account(Universe(stocks=["THIN", "BIG"]), cash=1e6, liquidity=Liquidity(dvframe()))
    d = pd.Timestamp("2024-01-09")
    f = a.buy_dollars(d, "THIN", 200_000, 10.0)                     # limit: 5% of 1.5M = $75,000 = 7,500 shares
    assert f.status == "FILLED" and f.shares == 7500
    assert f.fee > 0.002 * f.shares * 10.0 - 1e-9                   # at least the 20 bps half-spread
    g = a.buy_dollars(d, "BIG", 200_000, 10.0)
    assert g.shares == 20_000 * 0.9999 // 1 or g.shares >= 19_990 and g.fee / (g.shares * 10.0) < 0.0004


def test_below_one_share_of_limit_is_rejected_and_sells_fill_partly():
    a = Account(Universe(stocks=["THIN"]), cash=1e6, liquidity=Liquidity(dvframe()))
    d = pd.Timestamp("2024-01-09")
    assert a.buy_shares(d, "THIN", 100, 1e5).status == "REJECTED" and "volume limit" in a.log[-1].reason
    a.pos["THIN"], a.avg_cost["THIN"] = 50_000.0, 10.0               # a big position in a thin stock
    s = a.sell_shares(d, "THIN", 50_000, 10.0)
    assert s.status == "FILLED" and s.shares == 7500 and a.pos["THIN"] == 42_500


def test_no_liquidity_object_means_the_old_flat_behaviour():
    idx = pd.bdate_range("2024-01-01", periods=30)
    rng = np.random.default_rng(0)
    prices = pd.DataFrame(20 * np.exp(np.cumsum(rng.normal(0, 0.01, (30, 12)), axis=0)), index=idx, columns=[f"T{i}" for i in range(12)])
    scores = pd.DataFrame(rng.normal(size=prices.shape), index=idx, columns=prices.columns)
    a1, e1 = run_account(prices, scores, k=5, every=5)
    a2, e2 = run_account(prices, scores, k=5, every=5, liquidity=None)
    assert np.allclose(e1.to_numpy(), e2.to_numpy()) and len(a1.filled) == len(a2.filled)


def test_run_account_with_liquidity_costs_more_in_thin_names():
    idx = pd.bdate_range("2024-01-01", periods=60)
    rng = np.random.default_rng(1)
    prices = pd.DataFrame(20 * np.exp(np.cumsum(rng.normal(0, 0.0, (60, 10)), axis=0)), index=idx, columns=[f"T{i}" for i in range(10)])
    scores = pd.DataFrame(rng.normal(size=prices.shape), index=idx, columns=prices.columns)
    thick = Liquidity(pd.DataFrame(500e6, index=idx, columns=prices.columns))
    thin = Liquidity(pd.DataFrame(1.2e6, index=idx, columns=prices.columns))
    _, e_thick = run_account(prices, scores, k=5, every=5, liquidity=thick, cash=1e6)
    _, e_thin = run_account(prices, scores, k=5, every=5, liquidity=thin, cash=1e6)
    assert e_thin.iloc[-1] < e_thick.iloc[-1]                       # flat prices: the only difference is cost and size limits
