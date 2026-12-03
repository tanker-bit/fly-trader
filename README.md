# fly-trader (STONKFLY)

**A real fruit-fly brain circuit, wired up to pick stocks, and tested honestly.**

fly-trader takes the wiring diagram of the *Drosophila* mushroom body (the fly's reward-learning centre), simulates it as a spiking neural network, and asks it to rank S&P 500 stocks. A league of flies is trained, culled and bred. The survivors run a long-only play-money account on the Investopedia stock simulator, where they read the account, choose trades and place orders without anyone in the loop.

> **Status (December 2026):** research project, live on play money since 2026-11-30.
> **Honest result:** no tradable edge has been found. The fly performs about the same as ridge regression and a one-day-reversal rule (rank IC around +0.01), and nothing survives multiple-testing correction.
> This is not financial advice, and nothing here touches real money.

---

## About

Most "AI trading" projects report the backtest that worked. This one does the opposite: it uses a biologically real circuit, gives it every fair chance, and then measures it against controls strict enough to catch luck.

- **Biology:** about 1,900 Kenyon cells, 70 output neurons and 300 dopamine neurons from the hemibrain connectome (neuPrint v1.2.1), simulated as leaky integrate-and-fire neurons. Only the Kenyon-cell-to-output synapses learn, through a dopamine-gated three-factor rule.
- **Selection:** a league of 20 flies per round. The best 10 are kept, children are bred from the winners, and the weights are saved. Every round is walk-forward, with a 21-day gap and a held-out validation window.
- **Statistics:** sign-flip tests, Holm / Benjamini-Hochberg / max-T corrections, a "luck bar" for the best result expected from noise, and controls (ridge, momentum, reversal, random, untrained fly) on the same data.
- **Live:** an autopilot runs the league's committee of flies on the Investopedia Trading Game ($100,000 play money), placing orders through the website in a visible browser window, with a 3D dashboard showing what it does.

Negative results are kept on purpose; see [Results](#results).

---

## How it works

```
 market features ──► Kenyon cells (sparse code) ──► output neurons ──► score = buy rate − sell rate
                                    ▲                                        │
                                    └──── dopamine = reward prediction error ◄┘ (forward return)
```

```
dW = lr × dopamine × eligibility(pre, post)        # KC → MBON synapses only
```

Each trading day the autopilot (`broker/autopilot.py`):

1. reads the account on the website: cash, holdings and open orders, which must add up to the account value;
2. refreshes prices (Yahoo) and S&P 500 membership (Wikipedia);
3. scores about 500 stocks with the league's kept flies (`league_v8`);
4. plans one day of the hold policy: an ETF core of at least 30%, a stock book of about 20 names, and a small short-term sleeve;
5. places the orders on the website, sells first, each checked against its preview, the live price (5% limit) and buying power;
6. saves the policy's memory and a snapshot of the account in `orders/`.

`orders/STOP` halts it between orders.

---

## Results

| Check | Outcome |
|---|---|
| League, 15+ rounds | Best validation IC +0.01 to +0.02, below the luck bar |
| 33-signal evaluation suite | Nothing significant after correction |
| Fly vs random Kenyon-cell code vs ridge | Indistinguishable |
| 9 extra SEC fundamentals | Failed a pre-registered screen |
| US-wide baselines (about 4,700 stocks) | Nothing beats chance |
| Account policies vs equal weight | Indistinguishable from each other; all trail equal weight |
| Final holdout (last 500 dates) | **Never opened** |
| Live play-money account | Started 2026-11-30 with 25 positions; too early to judge |

Reports: [`reports/`](reports/) (evaluation suites) and [`reports/tables/`](reports/tables/) (diagnostic CSVs).

**Known bias:** the stock universe misses names that were dropped from the index and then delisted, so stock-picking results are probably flattered. Treat positive stock results as upper bounds.

---

## Repository layout

```
fly-trader/
├── connectome/      neuPrint download, mushroom-body weight matrix
├── sim/             leaky integrate-and-fire simulator
├── learning/        fly agent, dopamine rule, ridge baseline
├── evolution/       early genome / evolution experiments (Stage 0)
├── tournament/      the league: train, validate, cull, breed; live scoring
├── env/             prices, index membership, SEC fundamentals, features, panels
├── evalkit/         statistics: sign-flip tests, corrections, costs
├── baselines/       buy-and-hold baseline
├── accounts/        long-only account, hold policy, ETF core, liquidity costs, order planner
├── broker/          Investopedia: autopilot, website order bot, account reader, availability, quotes
├── dashboard/       dashboard controller and canvases (league state → scene)
├── dashboard3d/     3D renderer for the live dashboard
├── experiments/     runnable scripts (league, evaluation, data builds, dashboard)
├── tests/           pytest suite
├── third_party/     modified copy of investopedia_simulator_api (MIT)
├── league_v7/ league_v8/   saved league configs
├── reports/         evaluation reports; tables/ holds result CSVs
├── docs/            game rules, library notes, images/
├── HANDOVER.md      current state and instructions for the next maintainer
├── previews/        renderer preview images
├── archive/         one-off patch scripts and old backups, kept for history
└── run_autopilot.cmd   daily launcher for a Windows scheduled task
```

Local only (gitignored): `.env`, `data*/`, `league_data*/`, `orders/`, `data_live/`, `results/`, `_scratch/`, and the browser profile and login files.

---

## Quick start (Windows, cmd)

**Research pipeline**

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m connectome.fetch_mb
python -m experiments.build_dataset_fund --user-agent "Your Name you@example.com"
python -m experiments.run_league --workers 4
python -m experiments.eval_suite --panel data_fundamentals/panel.parquet
python -m pytest -q tests
```

- `connectome.fetch_mb` needs a free neuPrint token in `.env` as `NEUPRINT_TOKEN=...` (neuprint.janelia.org). Never commit `.env`.
- SEC EDGAR requires a real User-Agent with your name and email, and at most 8 requests per second.
- Never pass `--final` unless you mean to spend the one-time holdout.

**Live play-money trading**

```
pip install playwright
python -m broker.trade_ui --login
python -m broker.autopilot --preview-only
python -m broker.autopilot
python experiments/visual_dashboard.py --trade-feed
```

1. `broker.trade_ui --login` logs in to Investopedia once, in the bot's own Edge profile.
2. `broker.autopilot --preview-only` runs a full day but stops at each order's preview.
3. `broker.autopilot` trades for real. Useful options: `--intraday` (plan on live prices before the close), `--offered-only`, `--max-drift 0.05`, `--offscreen`.
4. `visual_dashboard.py --trade-feed` watches the fly trade on the 3D dashboard. `--selftest` checks it without a GPU.

Everything is logged to `orders/autopilot.log`. Investopedia's terms of service restrict automated access; read them before running this.

---

## Roadmap

- [x] Connectome → LIF simulator → stock score, with dopamine-gated learning
- [x] Walk-forward league with controls, culling, breeding and an untouched holdout
- [x] Point-in-time S&P 500 membership and SEC fundamentals; US-wide universe
- [x] Strict evaluation kit
- [x] Long-only account with hold policy, ETF core and liquidity costs
- [x] 3D live dashboard
- [x] Autopilot on the Investopedia game (live since 2026-11-30)
- [ ] First rebalance and first sells on the live account
- [ ] Record the site's own order confirmations in the trade log
- [ ] Scheduled daily runs, then a Raspberry Pi 4 runner
- [ ] Survivorship-free universe (prices for removed S&P names)

---

## Data sources

- Hemibrain connectome via [neuPrint](https://neuprint.janelia.org)
- Yahoo Finance (prices), SEC EDGAR (fundamentals), Wikipedia (index membership)
- [Investopedia Stock Simulator](https://www.investopedia.com/simulator/) (play-money game)

Please respect each source's terms and rate limits.

## Third-party code

`third_party/investopedia_simulator_api/` is a **modified copy** of [dchrostowski/investopedia_simulator_api](https://github.com/dchrostowski/investopedia_simulator_api) by Dan Chrostowski, used under the MIT License (see the `LICENSE` file in that folder). Its saved logins, tokens, keys and browser profile were removed before publishing.

## Disclaimer

For research and education only. Not investment advice. Backtests are not predictions, and play-money results are not real trading results.
