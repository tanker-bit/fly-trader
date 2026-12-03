"""U6: baselines on the big US panel (no league). Does ANYTHING score the stocks better than chance, and does the fly beat ridge?

    python -m experiments.baseline_us --panel data_us/panel_us_fund.parquet --sectors data_us/sectors_us.csv
    python -m experiments.baseline_us --panel data_us/panel_us.parquet --sectors data_us/sectors_us.csv --no-fly      (price features only, fast)
    python -m experiments.baseline_us ... --config league_v7/config.json   (fly settings: connectome files, sim_ms, warm_ms)

Walk-forward, like the league: dates are thinned to every `--every` trading days (default 5), the label is the sector-neutral "5+21+63"
(gap = 63 days, so every split leaves that many days between the last training date and the first scored date). A round trains on all
earlier dates (ridge: the latest `--ridge-days`) and scores the next `--val` dates. Scored every round:
    ridge, reversal (-ret_1), momentum 12-1, random, fly untrained (default genome), fly trained online on the dates before each round.
The fly scores a random sample of `--fly-stocks` stocks per date (a full 2000-stock date would take minutes); its IC is the rank
correlation inside that sample, an unbiased but noisier estimate.
Prints the mean IC per method with a t-statistic over rounds' dates, the mean IC by year, and the difference to ridge.
Never touches the last `--holdout` dates (default 500 days): that is for --final, which is NOT run here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from env.features import feature_columns
from experiments.backtest import MARKET_COLS
from learning.ridge import fit_ridge, predict
from tournament.data import load_panel, rank_ic
from tournament.labels import load_sectors, make_labels


def build_days(panel: pd.DataFrame, sectors: dict | None, label: str, every: int, since: str | None, holdout: int, min_stocks: int = 50):
    """-> (dates, days, feats, gap). days[i] = (tickers, X float32, y float64) for thinned date i; the last `holdout` trading days are dropped."""
    feats = [c for c in feature_columns(panel) if c not in MARKET_COLS]
    y, gap = make_labels(panel, label, sectors)
    alld = panel.index.get_level_values("date").unique().sort_values()
    keep = alld[: len(alld) - holdout] if holdout else alld
    if since:
        keep = keep[keep >= pd.Timestamp(since)]
    keep = keep[::every]
    sel = panel.index.get_level_values("date").isin(keep) & y.notna().to_numpy()
    sub = panel.loc[sel, feats]
    ys = y[sel].to_numpy(float)
    X = np.nan_to_num(sub.to_numpy(np.float32))
    di = sub.index.get_level_values("date")
    tk = sub.index.get_level_values("ticker").to_numpy()
    dates, days = [], []
    for d in keep:
        m = np.flatnonzero(di == d)
        if len(m) >= min_stocks:
            dates.append(d)
            days.append((tk[m], X[m], ys[m]))
    return dates, days, feats, gap


def walk_forward(days, feats, gap_dates, train_dates, val_dates, ridge_dates, score_every, fly_stocks, fly_factory=None, fly_train_per_date=8, seed=0):
    """Returns {method: {date_index: IC}}. fly_factory() -> object with .score(X) (untrained) and .train(X, y, n) / .score(X) (trained), or None."""
    rng = np.random.default_rng(seed)
    out: dict[str, dict[int, float]] = {k: {} for k in ("ridge", "reversal (-ret_1)", "momentum 12-1", "random")}
    i_rev, i_mom = feats.index("ret_1"), feats.index("mom_12_1")
    untrained = trained = None
    if fly_factory:
        untrained, trained = fly_factory(), fly_factory()
        out["fly untrained"], out["fly trained"] = {}, {}
    fly_done = -1
    c = train_dates - 1
    while c + gap_dates + val_dates <= len(days):
        lo = max(0, c - ridge_dates + 1)
        X = np.vstack([days[i][1] for i in range(lo, c + 1)])
        y = np.concatenate([days[i][2] for i in range(lo, c + 1)])
        coef, xm = fit_ridge(X, y)
        if trained is not None:
            for i in range(fly_done + 1, c + 1):
                _, Xi, yi = days[i]
                trained.train(Xi, yi, min(fly_train_per_date, len(Xi)), rng)
            fly_done = c
        v0 = c + gap_dates
        for i in range(v0, v0 + val_dates):
            _, Xi, yi = days[i]
            out["ridge"][i] = rank_ic(predict(Xi, coef, xm), yi)
            out["reversal (-ret_1)"][i] = rank_ic(-Xi[:, i_rev], yi)
            out["momentum 12-1"][i] = rank_ic(Xi[:, i_mom], yi)
            out["random"][i] = rank_ic(rng.normal(size=len(Xi)), yi)
            if untrained is not None and (i - v0) % score_every == 0:
                j = rng.choice(len(Xi), size=min(fly_stocks, len(Xi)), replace=False)
                out["fly untrained"][i] = rank_ic(untrained.score(Xi[j]), yi[j])
                out["fly trained"][i] = rank_ic(trained.score(Xi[j]), yi[j])
        c += val_dates
    return out


def _stat(v):
    v = np.asarray(list(v), float)
    n = len(v)
    sd = v.std(ddof=1) if n > 1 else 0.0
    return v.mean(), (v.mean() / sd * np.sqrt(n) if sd > 0 else float("nan")), n


def report(res, dates, ridge_key="ridge"):
    L = ["", f"{'method':<22}{'mean IC':>9}{'t':>7}{'dates':>7}{'IC>0':>7}   (t counts scored dates; dates are 5 days apart and labels overlap, so read t as a rough guide)"]
    for k, d in res.items():
        m, t, n = _stat(d.values())
        L.append(f"{k:<22}{m:>+9.4f}{t:>7.2f}{n:>7}{np.mean(np.array(list(d.values())) > 0):>7.0%}")
    L += ["", "difference to ridge on the dates both were scored:"]
    for k, d in res.items():
        if k == ridge_key:
            continue
        dd = [d[i] - res[ridge_key][i] for i in d]
        m, t, n = _stat(dd)
        L.append(f"  {k:<22}{m:>+9.4f}  t {t:>6.2f}")
    yrs = sorted({dates[i].year for d in res.values() for i in d})
    L += ["", "mean IC by year:", f"{'year':<6}" + "".join(f"{k[:14]:>16}" for k in res)]
    for y in yrs:
        row = f"{y:<6}"
        for d in res.values():
            v = [x for i, x in d.items() if dates[i].year == y]
            row += f"{np.mean(v):>+16.4f}" if v else f"{'':>16}"
        L.append(row)
    return "\n".join(L)


class FlyBox:
    """Wraps one league fly (default genome) so walk_forward can train and score it."""

    def __init__(self, cfg, n_obs, genome=None):
        from tournament.genome import default_genome
        from tournament.league import build_agent
        self.ag = build_agent(genome or default_genome(), cfg, n_obs)
        self.g = genome or default_genome()
        self.n = 0

    def score(self, X):
        from tournament.league import fly_scores
        return fly_scores(self.ag, X)

    def train(self, X, y, k, rng):
        for j in rng.choice(len(X), size=k, replace=False):
            self.ag.syn.lr = self.g["lr0"] / (1.0 + self.n / self.g["tau_anneal"])
            self.ag.reset_state()
            self.ag.act(X[j])
            self.ag.learn_counterfactual(self.ag.last_pre.copy(), y[j])
            self.n += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", default="data_us/panel_us_fund.parquet")
    ap.add_argument("--sectors", default="data_us/sectors_us.csv")
    ap.add_argument("--label", default="5+21+63")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--since", default=None)
    ap.add_argument("--holdout", type=int, default=500)
    ap.add_argument("--train", type=int, default=1000, help="trading days before the first scored round")
    ap.add_argument("--val", type=int, default=252, help="trading days scored per round")
    ap.add_argument("--ridge-days", type=int, default=2500)
    ap.add_argument("--score-every", type=int, default=2, help="fly: score every k-th date of a round")
    ap.add_argument("--fly-stocks", type=int, default=300)
    ap.add_argument("--no-fly", action="store_true")
    ap.add_argument("--config", default="league_v7/config.json")
    ap.add_argument("--out", default=None, help="optional csv of per-date ICs")
    a = ap.parse_args()
    print("loading the panel ...", flush=True)
    panel = load_panel(a.panel)
    sectors = load_sectors(a.sectors) if a.sectors and Path(a.sectors).exists() else None
    print(f"  {len(panel):,} rows; building labels and thinned dates ...", flush=True)
    dates, days, feats, gap = build_days(panel, sectors, a.label, a.every, a.since, a.holdout)
    del panel
    print(f"  {len(dates)} dates ({dates[0].date()} .. {dates[-1].date()}), {len(feats)} features, ~{int(np.mean([len(d[0]) for d in days]))} stocks a day, "
          f"gap {gap} days", flush=True)
    gap_d, tr_d, val_d = -(-gap // a.every), a.train // a.every, max(1, a.val // a.every)
    ridge_d = a.ridge_days // a.every
    factory = None
    if not a.no_fly:
        cfg = json.loads(Path(a.config).read_text())
        factory = lambda: FlyBox(cfg, len(feats))
    res = walk_forward(days, feats, gap_d, tr_d, val_d, ridge_d, a.score_every, a.fly_stocks, factory)
    print(report(res, dates))
    if a.out:
        pd.DataFrame({k: pd.Series({dates[i]: v for i, v in d.items()}) for k, d in res.items()}).sort_index().to_csv(a.out)
        print(f"\nper-date ICs written to {a.out}")
    print("\n(--final was not run; the last", a.holdout, "days were not touched.)")


if __name__ == "__main__":
    main()
