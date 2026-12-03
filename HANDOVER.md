# HANDOVER: fly-trader / STONKFLY

**For the AI assistant on the user's home PC. Written 2026-12-03 on the lab PC.**
This file replaces all earlier handovers (`PROJECT_HANDOVER_CURRENT.md`, `LAB_SESSION_HANDOVER.md`, `HOME_START.md`). They were removed from the tree; the last commit that still has them is `c9807fb`. Recover any of them with `git show c9807fb:docs/handover/<name>` if you need the old audit detail.

Read this whole file before doing anything. Then read `README.md` for the public description of the project.

---

## 1. What the project is (30 seconds)

A research project that simulates the real fruit-fly mushroom-body connectome (hemibrain, neuPrint) as a spiking network and uses its output to rank S&P 500 stocks. A league of flies is trained, culled and bred. The committee of the 10 kept flies in `league_v8` now trades a **play-money** account on the **Investopedia Trading Game** by itself, through the website, in a visible Edge window.

**Research result: no tradable edge.** The fly is about as good as ridge regression and a one-day-reversal rule (rank IC about +0.01), and nothing survives multiple-testing correction. The final holdout (the last 500 dates) has **never** been opened.

---

## 2. Current state (2026-12-03)

**Live trading**
- The autopilot (`python -m broker.autopilot`) has traded for real since **2026-11-30**. That first run submitted 25 buys, all filled; 1 failed (DVA, 18 shares, a site error). All orders came from the script, none by hand.
- Account (website read, 2026-12-03 16:41): value **$100,222**, cash **$4,515**, buying power $52,368, **25 holdings**, 0 open orders. ETF core is 35% of value.
- Every run since 11-30 has planned **no orders**. That is expected: the hold policy rebalances fully every **63 trading days** (about early March 2027) and refills empty slots every **21 trading days** (about the end of December 2026, which may buy into the empty DVA slot). Stop-losses are checked daily, so a sell can happen any day.
- The next order will be the bot's **first sell** (from a stop or a rebalance) or its first refill buy. Watch that run.
- The last trading run was on the lab PC on 2026-12-03 at 16:48: no orders. Policy memory is as of 2026-12-03 (section 9).

**Git**
- `https://github.com/tanker-bit/fly-trader`, branch `main`. As of this file, `main` = `origin/main` plus this handover commit (if pushed). Commit author is `tanker-bit`.
- On the lab PC, git refused the repo ("dubious ownership") because the drive's files are owned by another Windows account. The workaround was `git -c safe.directory=<repo path> ...` per command; global config was not changed.

**Tests:** **375 passed** on 2026-12-03 (Python 3.14.10).

---

## 3. Machines, folders and the two things that do NOT travel through GitHub

| | Lab PC | Home PC |
|---|---|---|
| Repo path | `D:\copy of github\github\fly-trader\fly-trader` | `D:\github\fly-trader\fly-trader` in the older handovers. **Ask the user** whether home uses that clone or this same drive |
| Python env used by `run_autopilot.cmd` | `D:\copy of github\github\fly-trader\.venv` (built for the lab user's Python) | the old home env was renamed on the lab PC to `..\.venv-broken-abdul` (it points to `C:\Users\abdul\...`, which only exists at home) |

**If home uses this same drive:** in the folder above the repo, swap the environments before running anything:
```
cd /d "<drive>:\copy of github\github\fly-trader"
ren .venv .venv-lab-autologon
ren .venv-broken-abdul .venv
```
(`run_autopilot.cmd` looks for `..\.venv-lab` first, then `..\.venv`.)

**Not on GitHub (gitignored, local only). Whichever PC runs the autopilot next must have the newest copies:**
1. **`orders/`**: the policy's memory (`orders/policy_state.json`), every day's plan and trade log, account snapshots (`orders/accounts/*.json`) and `orders/autopilot.log`. If the home PC has an older `orders/` folder, the hold policy plans from stale memory. The newest one is on the lab drive (as of 2026-12-03).
2. **The bot's Edge login profile** (`data_live/edge_profile`, plus other `data_live/` caches). Each PC needs its own login: `python -m broker.trade_ui --login`, sign in, go to the simulator, and leave Edge open until it prints "signed in".

Also local only: `.env` (neuPrint token), `data/`, `data_fundamentals/`, `data_us/prices|sec/`, `league_data*/`, `results/`, `probe_out.json`, `_scratch/`.

---

## 4. How to run (Windows cmd, from the repo folder)

```
cd /d "<repo path>"
..\.venv\Scripts\python.exe -m pytest -q tests
..\.venv\Scripts\python.exe -m broker.autopilot --preview-only
..\.venv\Scripts\python.exe -m broker.autopilot
run_autopilot.cmd
..\.venv\Scripts\python.exe experiments\visual_dashboard.py --trade-feed
```

1. `pytest`: expect 375 passed.
2. `autopilot --preview-only`: a full day that stops at each order's preview; nothing is submitted, and the policy memory is not updated.
3. `autopilot`: trades for real. Options: `--intraday` (plan on live prices before the close), `--offered-only`, `--max-drift 0.05`, `--offscreen`.
4. `run_autopilot.cmd`: the same as step 3, for a Windows scheduled task.
5. `visual_dashboard.py --trade-feed`: the 3D dashboard showing the fly on the website. Check it with `--selftest`.

- Run the autopilot once per trading day, **after 16:15 New York time** (or with `--intraday` before the close).
- **Off switch:** create the file `orders\STOP`; the bot halts between orders.
- Log: `orders\autopilot.log`. Plans: `orders\<date>\plan.txt`. Trades: `orders\<date>\trade_log.csv`.

**Fresh Python setup** (the lab PC had none; this is what worked):
```
winget install -e --id Python.Python.3.14 --scope user
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip numpy scipy pandas pyarrow gymnasium neuprint-python yfinance python-dotenv requests certifi ratelimit tzdata playwright pygame-ce moderngl PyOpenGL pillow pytest
```
Run the last two lines in the folder **above** the repo. `requirements.txt` lists only the research packages. Playwright uses the installed Edge, so no browser download is needed. Node.js is optional (only the vendored library's login scripts use it).

---

## 5. Repository layout (reorganised 2026-12-03)

| Folder | What |
|---|---|
| `connectome/`, `sim/`, `learning/`, `evolution/` | connectome download, LIF simulator, fly agent and dopamine rule, early evolution |
| `tournament/` | league (train, validate, cull, breed) and live scoring (`live.py`, `live_features.py`) |
| `env/`, `evalkit/`, `baselines/` | data, features and panels; statistics; buy-and-hold |
| `accounts/` | account, hold policy (`hold_policy.py`, preset MIX), ETF core, liquidity, order planner, policy memory |
| `broker/` | **live:** `autopilot.py`, `trade_ui.py` (website bot), `site_account.py`, `daily_run.py`, `availability.py`, `game_quotes.py`, `session_guard.py`, `live_*.py` |
| `dashboard/`, `dashboard3d/` | dashboard controller and 3D renderer |
| `experiments/` | runnable scripts (league, evaluation, data builds, `visual_dashboard.py`) |
| `tests/` | pytest suite (375 tests) |
| `league_v7/`, `league_v8/` | saved league configs; `league_v8` is the live committee |
| `reports/` | evaluation reports; `reports/tables/` has the result CSVs that used to sit in the root |
| `docs/` | game rules, library notes, `images/` |
| `archive/one_off/` | old patch scripts and `.bak` copies, kept for history |
| `third_party/investopedia_simulator_api/` | modified MIT copy of dchrostowski's library (secrets removed) |

---

## 6. Rules (from the user; keep them)

1. **Never run `--final`.** The holdout is spent only on an explicit decision by the user.
2. **Secrets:** never read, print or commit `.env`, `bridge_key.txt`, `browser_profile/`, `data_live/edge_profile`, session and token files, `credentials.json`, `access_token.json`, `probe_out.json`. Never send the user's email to outside services without asking. The SEC needs the user's name and email in its User-Agent, so ask first.
3. **Orders:** the fly places orders through the autopilot, not the AI by hand. Start a real trading run only when the user asks for it. Never delete or rewrite files in `orders/`: they are the policy's memory and the record of real trades.
4. **Git:** the user decides when to commit and push. Before any `git add`, make sure `.gitignore` still keeps out `orders/`, `data_live/`, bulk data, `*.pkl`, `*.parquet` and secrets.
5. **Working style:** the user works in Windows **cmd** (use `cd /d`; give one command per line, never PowerShell syntax). Keep replies short. Work in whole features when you can run Python and the tests yourself, and give the user exact commands to check each change.
6. **Do not repeat** dead ends: league variants, richer fundamentals, blends and rules-vs-flies all show no edge. Login is solved by the website bot; do not try Python-only logins or Cloudflare workarounds (headless Edge is blocked, so use a normal or `--offscreen` window).
7. The 3D dashboard is finished. Change it only for the trade view.

---

## 7. NEXT GOAL (stated by the user, 2026-12-03)

> **Get the fly to buy any and all stocks that Investopedia allows, except leveraged ETFs and options.**

Today the fly picks only from the **S&P 500** (about 500 names, from `data_live/universe`), plus a short hand-made list of plain ETFs (`APPROVED_ETFS` in `accounts/instruments.py`). The goal is to widen that to everything the game lets you buy.

**What the game allows** (`docs/investopedia_game_rules.md`): US-listed stocks and ETFs, no commission, no minimum price (penny stocks are allowed), no volume or diversification limits. Options, shorting and margin are available in the game, but the fly stays **long-only and cash-only** (no options, no shorting, no margin).

**What already exists to build on**
- `experiments/build_us_universe.py`, `fetch_us_prices.py`, `fetch_us_sec.py`, `build_us_panel.py`, `env/panel_us.py`: a US-wide universe (about 4,680 tradable common stocks on NYSE, Nasdaq and NYSE American), prices, SEC fundamentals for about 3,694 companies, and a chunked panel (10.3M rows).
- `accounts/liquidity.py` (U5): spread and impact costs plus our own cap of 5% of daily dollar volume. It is **our** safety rule, not a game rule.
- `broker/availability.py`: checks whether the game offers a symbol. Only 50 have been checked so far (`data_us/game_availability.csv`). A full run over about 4,630 stocks takes about 2.5 hours.
- `accounts/instruments.py` already refuses leveraged, inverse and volatility ETFs everywhere.

**Work to do (suggested order)**
1. **Availability:** run the full check over the US universe and all candidate ETFs, then save the game's list. Re-check symbols that fail once, because rate limits and network errors look like "not offered". Handle the spellings the game uses (BRK.B vs BRK-B).
2. **Instruments:** replace the fixed ETF list with "every ETF the game offers, minus leveraged ones". `instruments.py` also blocks **inverse and volatility** products today. **Ask the user** whether those stay blocked, since the goal names only leveraged ETFs. Keep the ETF-core rule (at least 30% in broad ETFs) unless the user changes it.
3. **Daily universe:** make `broker/daily_run.py` and `tournament/live*.py` score the whole offered universe instead of the S&P 500 list. Live price refresh grows from 506 to about 5,000 symbols, so check Yahoo's speed and rate limits.
4. **Scoring outside the S&P 500:** the `league_v8` flies were trained on the S&P 500 panel only, so scoring small caps uses them outside what they learned. Options: score with the current flies anyway, or retrain a league on the US panel. The US-panel baselines found nothing beats chance, so tell the user this plainly; it is their call.
5. **Penny stocks and liquidity:** the game allows them; our liquidity filter and 5% volume cap keep them out. **Ask the user** whether to keep a floor (minimum price or dollar volume) or allow everything.
6. **Tests:** cover the new universe, the instrument rules (leveraged ETFs and options are never tradable), and a preview run on the real site (`--preview-only`) before the first real run with the wider universe.

Rules still apply: long-only, cash-only, whole shares, the fly places orders through the autopilot, and never `--final`.

---

## 8. Open tasks (priority order)

0. **The next goal in section 7.**
1. **Watch the first sell or refill.** Check `orders\autopilot.log`, the plan, and the website's Portfolio and Order Status afterwards.
2. **Fix the trade log `detail` column** (`broker/trade_ui.py`). On submit it records the cookie banner text ("By clicking 'Accept All Cookies'...") instead of the site's confirmation. Fills are only confirmed by the next account read. Test on `tests/fake_trade_page.html`, never on the real site.
3. **DVA failed on 2026-11-30** (`Failed to execute trade: TypeError: Cannot destructure property 'data' ... as it is null`). It is not in the policy memory, so nothing is out of sync. Ask the user whether to retry it before the 21-day refill.
4. **Schedule the autopilot** as a Windows task (`run_autopilot.cmd`) once the first sell or refill has run cleanly. Until now it has been started by hand.
5. **Data gaps:** SNDK, AES and TECH have had days with no price (scored on the last known price). 490 scored stocks have never been checked against the game; use `broker.availability` or `--offered-only` if an order fails on an unknown symbol.
6. Later: Raspberry Pi 4 runner; survivorship-free universe; decide whether the research continues (the user's call).

---

## 9. Log of this session (lab PC, 2026-12-03)

- Handovers audited and corrected (they wrongly said no real order was ever placed).
- README rewritten with an About section; the root decluttered (CSVs to `reports/tables/`, one-offs to `archive/`). Commit `c9807fb`, pushed to `origin/main`.
- Python 3.14.10 installed on the lab PC; `.venv` rebuilt; 375 tests pass.
- Bot login done on the lab PC; preview run at 16:41: no orders.
- Real trading run at 16:48-16:50: account read OK (value $100,222.22, 25 holdings); 497 stocks scored; **no orders** (no rebalance due, no stop hit). Policy memory was accepted: `orders/policy_state.json` is now **as of 2026-12-03**, on the lab drive. Copy `orders/` to the home PC before running there, or run from this drive.
