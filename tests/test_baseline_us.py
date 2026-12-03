import numpy as np
import pandas as pd

from experiments.baseline_us import build_days, report, walk_forward


def make_panel(n_dates=700, n_st=60, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2012-01-02", periods=n_dates)
    tick = [f"S{i}" for i in range(n_st)]
    idx = pd.MultiIndex.from_product([dates, tick], names=["date", "ticker"])
    n = len(idx)
    p = pd.DataFrame({"ret_1": rng.normal(size=n), "mom_12_1": rng.normal(size=n), "other": rng.normal(size=n)}, index=idx).astype(np.float32)
    # planted skill: 'other' predicts every horizon; noise on top
    for h in (5, 21, 63):
        p[f"fwd_ret_{h}"] = (0.02 * p["other"] + rng.normal(scale=0.05, size=n)).astype(np.float32)
    p["fwd_ret"] = (0.005 * p["other"] + rng.normal(scale=0.02, size=n)).astype(np.float32)
    return p


class Stub:
    def __init__(self):
        self.trained = 0

    def score(self, X):
        return X[:, 2]

    def train(self, X, y, k, rng):
        self.trained += k


def test_build_days_thins_and_respects_holdout():
    p = make_panel()
    dates, days, feats, gap = build_days(p, None, "5+21+63", every=5, since=None, holdout=100)
    assert gap == 63 and feats == ["ret_1", "mom_12_1", "other"]
    assert dates[-1] <= p.index.get_level_values("date").unique()[-101]
    assert all(b - a >= pd.Timedelta(days=5) for a, b in zip(dates, dates[1:]))
    assert all(np.isfinite(d[2]).all() for d in days)


def test_walk_forward_finds_planted_signal_and_not_noise():
    p = make_panel()
    dates, days, feats, gap = build_days(p, None, "5+21+63", every=5, since=None, holdout=0)
    stubs = iter([Stub(), Stub()])
    res = walk_forward(days, feats, 13, 40, 10, 100, 1, 40, lambda: next(stubs))
    assert np.mean(list(res["ridge"].values())) > 0.1
    assert np.mean(list(res["fly trained"].values())) > 0.1
    assert abs(np.mean(list(res["random"].values()))) < 0.05
    assert abs(np.mean(list(res["reversal (-ret_1)"].values()))) < 0.05
    txt = report(res, dates)
    assert "difference to ridge" in txt and "mean IC by year" in txt


def test_no_training_dates_leak_into_scored_dates():
    p = make_panel()
    dates, days, feats, gap = build_days(p, None, "5+21+63", every=5, since=None, holdout=0)
    scored = walk_forward(days, feats, 13, 40, 10, 100, 1, 40)["ridge"]
    assert min(scored) >= 40 - 1 + 13
