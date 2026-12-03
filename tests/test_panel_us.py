"""Run: python -m pytest tests/test_panel_us.py -q"""
import numpy as np
import pandas as pd

from env.panel_us import build_us_panel, top_by
from tournament.labels import horizon_excess


def world(n_dates=620, n=40, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=n_dates)
    tick = [f"S{i}" for i in range(n)]
    close = pd.DataFrame(50 * np.exp(np.cumsum(rng.normal(0, 0.02, (n_dates, n)), axis=0)), index=dates, columns=tick)
    vol = pd.DataFrame(rng.uniform(1e5, 1e6, (n_dates, n)), index=dates, columns=tick)
    member = pd.DataFrame(rng.random((n_dates, n)) > 0.15, index=dates, columns=tick)      # members flicker in and out
    return close, vol, member


def test_chunked_build_equals_one_big_build():
    close, vol, member = world()
    a = build_us_panel(close, vol, member, chunk_days=10_000)
    b = build_us_panel(close, vol, member, chunk_days=130)
    assert len(a) == len(b) > 5000
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index())


def test_rows_only_for_members_and_float32_and_labels_present():
    close, vol, member = world()
    p = build_us_panel(close, vol, member, chunk_days=200)
    m = member.stack()
    keys = list(zip(p.index.get_level_values("date"), p.index.get_level_values("ticker")))
    assert all(m[k] for k in keys[:2000])
    assert (p.dtypes == np.float32).all()
    for c in ("fwd_ret", "fwd_excess", "fwd_ret_5", "fwd_ret_21", "fwd_excess_21", "fwd_ret_63"):
        assert c in p.columns
    assert p["fwd_ret_63"].notna().mean() > 0.8


def test_a_stock_that_leaves_the_member_set_keeps_its_forward_label():
    close, vol, member = world(n_dates=500, n=30)
    member.loc[member.index[300]:, "S0"] = False                             # S0 stops being tradable at day 300
    member.loc[:member.index[299], "S0"] = True
    p = build_us_panel(close, vol, member, chunk_days=120)
    d = close.index[280]                                                     # 20 days before it leaves: its 63-day window crosses the exit
    want = close["S0"].iloc[280 + 63] / close["S0"].iloc[280] - 1
    got = p.loc[(d, "S0"), "fwd_ret_63"]
    assert np.isclose(got, want, atol=1e-5)
    assert (d, "S0") in p.index and (close.index[320], "S0") not in p.index


def test_top_by_keeps_the_most_liquid_each_day():
    dates = pd.bdate_range("2020-01-01", periods=3)
    member = pd.DataFrame(True, index=dates, columns=list("ABCD"))
    member.loc[dates[1], "D"] = False
    score = pd.DataFrame([[1, 2, 3, 4], [1, 2, 3, 99], [4, 3, 2, 1]], index=dates, columns=list("ABCD"), dtype=float)
    t = top_by(member, score, 2)
    assert list(t.columns[t.iloc[0]]) == ["C", "D"] and list(t.columns[t.iloc[1]]) == ["B", "C"] and list(t.columns[t.iloc[2]]) == ["A", "B"]


def test_labels_use_the_stored_horizon_returns_and_match_the_old_path_when_nobody_leaves():
    close, vol, member = world(n_dates=500, n=30)
    p = build_us_panel(close, vol, pd.DataFrame(True, index=close.index, columns=close.columns), chunk_days=400)
    new = horizon_excess(p, 63)
    old = horizon_excess(p.drop(columns=["fwd_ret_63"]), 63)
    both = pd.concat([new, old], axis=1).dropna()
    assert len(both) > 3000 and np.allclose(both.iloc[:, 0], both.iloc[:, 1], atol=1e-4)
