# fly-trader (STONKFLY)

**Can a simulated fruit-fly brain pick stocks?** This research project wires the real *Drosophila* mushroom-body connectome (hemibrain: Kenyon cells to output neurons, with dopamine-gated learning) into a stock-ranking pipeline, then tests it with unusually strict statistics.

> **Status: research only. No tradable edge has been demonstrated.** The honest result so far is that the fly performs about the same as a random sparse code and a ridge regression (roughly +0.01 rank IC), and nothing survives multiple-testing correction. This is not financial advice and nothing here trades real money.

## The idea

The fly mushroom body is a reward-learning circuit:

- **Kenyon cells (KCs):** a sparse code of the sensory input
- **Dopaminergic neurons (DANs):** signal reward and punishment
- **Mushroom body output neurons (MBONs):** drive behaviour (here: sell / hold / buy)

The connectome fixes the wiring. Only the KC -> MBON synapses learn, via a three-factor rule:

```
dW = lr * dopamine * eligibility(pre, post)
```

Market features are encoded as input currents into the KCs. MBON firing rates are decoded into a score
(buy-group rate minus sell-group rate), and stocks are ranked by that score. Dopamine is the reward
prediction error of the stock's forward return.

## What is in it

- **Real connectome.** About 1,900 Kenyon cells, 70 output neurons (MBONs) and 300 dopamine neurons from neuPrint (hemibrain v1.2.1), simulated as a leaky integrate-and-fire network. Only the KC-to-MBON synapses learn.
- **Fly learning.** A three-factor rule (pre-synaptic activity x post-synaptic activity x dopamine), with dopamine as reward prediction error and counterfactual (full-information) updates.
- **A league of flies.** 20 flies per round; the top 10 are kept, the rest culled, children bred from winners and weights saved between rounds. Each round trains on the past, leaves a 21-day gap, and validates on the next window. An untouched final holdout (last 500 dates) is only opened once, with `--final`.
- **Point-in-time data.** S&P 500 membership including removed constituents (Wikipedia), SEC EDGAR XBRL fundamentals aligned by *filing date* with a one-day lag, and 11 fundamental features. Known gap: delisted names without prices are still missing (survivorship bias).
- **Honest evaluation kit (`evalkit/`).** Sign-flip tests on monthly IC series (valid for correlated stocks), Holm, Benjamini-Hochberg and studentized max-T corrections, power from real IC dispersion, sector-neutralization, and decile long-short with trading costs. 33 signals compared against the fly, including random-feature controls.
- **Every round has controls** on the same window: ridge, 12-1 momentum, reversal, random, untrained fly, plus a "luck bar" (the best IC expected from pure noise given how many agents were tried).

## Results so far

| Check | Outcome |
|---|---|
| League, 15 rounds | Best validation IC near +0.01 to +0.02 after round 0; below the luck bar |
| 33-signal evaluation suite | No signal significant after correction |
| Fly vs random KC code vs ridge | Indistinguishable |
| Final holdout | Not opened |

Negative results are kept on purpose. See `reports/` for the generated evaluation reports.

## Project layout

```
connectome/   neuPrint download and weight matrix
sim/          leaky integrate-and-fire simulator
learning/     fly agent, dopamine rule, ridge baseline
tournament/   league: train, validate, cull, breed, save weights
env/          prices, S&P 500 membership, SEC fundamentals, features
evalkit/      statistics and portfolio tests
experiments/  runnable scripts
reports/      generated evaluation reports
tests/        unit tests
```

## Quickstart (Windows Command Prompt)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
echo NEUPRINT_TOKEN=your_token_here> .env
python -m connectome.fetch_mb
python -m experiments.build_dataset_fund --user-agent "Your Name you@example.com"
python -m experiments.run_league --workers 4
python -m experiments.eval_suite --panel data_fundamentals/panel.parquet
```

- Get a free token at neuprint.janelia.org. `.env` is gitignored: never commit it.
- SEC EDGAR requires a real User-Agent with your name and contact email and at most 8 requests per second.
- A league round takes about 10 minutes with 4 workers on a 12-thread machine.

## Simulated accounts and known limits

**Simulated accounts.** Every fly can trade a pretend $1,000,000 account (`accounts/`): long-only, whole shares, 10 bps cost per trade, no shorting, no options, only stocks from the league universe plus approved plain ETFs (leveraged, inverse and volatility funds are refused by the engine). A fly can only sell what it owns. The default policy (`accounts/hold_policy.py`, preset `MIX`) keeps at least 30% of the account in broad-market or multi-sector ETFs at all times (target 35%, checked every day), holds a stock book of about 20 names for the medium to long term, and uses a small short-term sleeve (about 5%). The sleeve has no profit target and no exit date: it sells a name when the fly's own ranking turns against it. Mechanical exits are limited to downside stops and a concentration cap. `python -m experiments.audit_trades` re-checks the fills independently (no short sales, no negative cash, core never under 30%).

**What the numbers say.** Over 15 rounds the account policies are statistically indistinguishable from each other and all trail an equal-weight benchmark of the same stocks; the calmer policy mainly cuts trading (about 120 fills per round instead of about 320) and drawdowns, not returns. This is a simulation, not a trading record.

**Survivorship bias (known, not fixed).** The price universe is S&P 500 names that still have price history. Stocks that were removed from the index and then delisted (bankruptcies, takeovers, collapses) are missing, so the fly never gets the chance to buy the ones that went to zero. This most likely flatters every stock-picking result in this repo:
- absolute returns of the stock book are probably too high;
- strategies that buy beaten-down names (the flies' weak reversal signal is the clearest case) are the most exposed, because the worst losers are exactly the missing ones;
- comparisons between policies on the same universe, and against the equal-weight benchmark of the same universe, are affected less but not immune;
- ETF results (SPY, VTI and the other core funds) do not have this problem, so stock results look better than ETF results by some unknown margin.
Treat positive stock results as upper bounds. The fix is a survivorship-free universe with prices for removed names (see the roadmap).

## Roadmap

- [x] Repo scaffold, trading env, buy-and-hold baseline
- [x] Extract the mushroom body subgraph from hemibrain (neuPrint)
- [x] Wire connectome -> LIF sim -> stock scoring
- [x] Dopamine-gated learning on KC -> MBON synapses
- [x] Walk-forward validation against ridge, momentum, reversal, random and untrained controls
- [x] League of flies: cull, breed, saved weights, untouched final holdout
- [x] Point-in-time SEC fundamentals and S&P 500 membership
- [x] Strict evaluation kit (sign-flip tests, multiple-testing corrections, costs)
- [ ] Survivorship-free universe (prices for removed S&P names)
- [ ] Live 3D / 2D dashboard replaying saved out-of-sample scores (in progress; never places trades)
- [ ] Paper trading (Alpaca / IBKR) with hard risk limits and a kill switch, only if an edge survives
- [ ] Live trading, only if paper results justify it

## Data sources

- Hemibrain via neuPrint: https://neuprint.janelia.org
- FlyWire (~139k neurons, considered, not used): https://flywire.ai
- Yahoo Finance (prices), SEC EDGAR (fundamentals), Wikipedia (index membership). Please respect each source's terms and rate limits.

## Disclaimer

For research and education only. Not investment advice. Backtests are not predictions. Past performance, simulated or not, does not guarantee future results.

## Third-party code

`third_party/investopedia_simulator_api/` is a **modified copy** of
[dchrostowski/investopedia_simulator_api](https://github.com/dchrostowski/investopedia_simulator_api)
by Dan Chrostowski, used under the MIT License (see the `LICENSE` file in that folder).
It has been changed for this project. Its saved logins, tokens, keys and browser profile
were removed before publishing.
