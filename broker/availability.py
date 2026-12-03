"""V3: which stocks of our universe does the Investopedia game offer? One cached yes/no per stock, asked through the browser bridge.

    python -m broker.availability --lib-dir D:\\github\\investopedia_simulator_api --limit 50          (small test first)
    python -m broker.availability --lib-dir D:\\github\\investopedia_simulator_api                      (everything; resumable, about 3 hours)

Needs node token_keeper.mjs running and logged in (read-only is enough). Symbols come from data_us/liquidity_summary.csv (stocks that were tradable
by our liquidity rule and still trade); our Yahoo-style class tickers are converted to the game's form (BRK-B -> BRK.B). One call per stock, at most
--per-minute (default 30). Answers are saved to data_us/game_availability.csv:
    symbol, game_symbol, status (yes / no / unknown), exchange, checked_at, note
yes = the game names an exchange for it; no = it does not; unknown = the call itself failed (never treated as 'no'; retried with --retry-unknown).
Resumable: symbols with yes/no are skipped. After 5 failed calls in a row it STOPS (bridge down, token expired, blocked) instead of filling the file with unknowns.
Prints a summary by exchange at the end. Never places an order.
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd

from broker.game_quotes import ApiError, Limiter, NotOffered, lookup_exchange

COLS = ["symbol", "game_symbol", "status", "exchange", "checked_at", "note"]
MAX_CONSECUTIVE_ERRORS = 5


def to_game_symbol(sym: str) -> str:
    return sym.strip().upper().replace("-", ".")


def load_cache(path) -> pd.DataFrame:
    p = Path(path)
    if p.exists():
        return pd.read_csv(p, keep_default_na=False, dtype=str)
    return pd.DataFrame(columns=COLS)


def todo(symbols, cache: pd.DataFrame, retry_unknown=False) -> list[str]:
    skip = ["yes", "no"] if retry_unknown else ["yes", "no", "unknown"]
    done = set(cache.loc[cache["status"].isin(skip), "symbol"]) if len(cache) else set()
    return [s for s in symbols if s not in done]


def run_check(symbols, lookup, cache_path, now=lambda: dt.datetime.now().isoformat(timespec="seconds"), save_every=25, log=print) -> dict:
    """lookup(game_symbol) -> dict with 'exchange' | raises NotOffered | raises ApiError. Appends results to the csv as it goes."""
    cache = load_cache(cache_path)
    rows, errs, stopped = [], 0, False
    counts = {"yes": 0, "no": 0, "unknown": 0}

    def flush():
        nonlocal cache, rows
        if rows:
            cache = pd.concat([cache[~cache["symbol"].isin([r["symbol"] for r in rows])], pd.DataFrame(rows, columns=COLS)], ignore_index=True)
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            cache.to_csv(cache_path, index=False)
            rows = []

    for i, s in enumerate(symbols, 1):
        g = to_game_symbol(s)
        try:
            rs = lookup(g)
            row = dict(symbol=s, game_symbol=g, status="yes", exchange=str(rs.get("exchange", "")), checked_at=now(), note="")
            errs = 0
        except NotOffered as e:
            row = dict(symbol=s, game_symbol=g, status="no", exchange="", checked_at=now(), note=str(e)[:120])
            errs = 0
        except ApiError as e:
            row = dict(symbol=s, game_symbol=g, status="unknown", exchange="", checked_at=now(), note=str(e)[:120])
            errs += 1
        counts[row["status"]] += 1
        rows.append(row)
        if i % save_every == 0:
            flush()
            log(f"  {i}/{len(symbols)}  yes {counts['yes']}  no {counts['no']}  unknown {counts['unknown']}")
        if errs >= MAX_CONSECUTIVE_ERRORS:
            stopped = True
            log(f"STOPPED after {errs} failed calls in a row (last: {row['note']}). Check that node token_keeper.mjs is running and logged in, then rerun: finished symbols are kept.")
            break
    flush()
    return dict(counts, stopped=stopped)


def universe_symbols(summary_csv) -> list[str]:
    d = pd.read_csv(summary_csv, keep_default_na=False, dtype={"symbol": str})      # tickers like NA / NAN are real symbols, not blanks
    d = d[d["symbol"].str.strip() != ""]
    d["last"] = pd.to_datetime(d["last"], errors="coerce")
    d["tradable_days"] = pd.to_numeric(d["tradable_days"], errors="coerce")
    d = d[(d["tradable_days"] > 0) & (d["last"] >= d["last"].max() - pd.Timedelta(days=10))]
    return sorted(str(x) for x in d["symbol"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lib-dir", required=True)
    ap.add_argument("--data", default="data_us")
    ap.add_argument("--limit", type=int, default=None, help="check at most this many new symbols (test run)")
    ap.add_argument("--per-minute", type=int, default=30)
    ap.add_argument("--retry-unknown", action="store_true")
    a = ap.parse_args()
    data = Path(a.data).resolve()
    out = data / "game_availability.csv"
    syms = universe_symbols(data / "liquidity_summary.csv")
    cache = load_cache(out)
    new = todo(syms, cache, a.retry_unknown)
    if a.limit:
        new = new[: a.limit]
    print(f"{len(syms):,} stocks in the universe, {len(cache):,} already answered, {len(new):,} to ask now (about {len(new) / max(1, a.per_minute):.0f} minutes)")
    from broker.session_guard import DUMMY_CREDENTIALS, prepare_session
    prepare_session(a.lib_dir)
    from constants import API_URL                    # noqa: E402  (the library's own modules)
    from queries import Queries                      # noqa: E402
    from session_singleton import Session            # noqa: E402
    lim = Limiter(60.0 / max(1, a.per_minute))
    res = run_check(new, lambda g: lookup_exchange(Session.login(DUMMY_CREDENTIALS), API_URL, Queries, g, lim), out)
    final = load_cache(out)
    print(f"\nthis run: yes {res['yes']}, no {res['no']}, unknown {res['unknown']}{'  (STOPPED early)' if res['stopped'] else ''}")
    print(f"file now holds {len(final):,} answers: " + ", ".join(f"{k} {v}" for k, v in final["status"].value_counts().items()))
    y = final[final["status"] == "yes"]
    if len(y):
        print("offered, by exchange: " + ", ".join(f"{k} {v}" for k, v in y["exchange"].value_counts().items()))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
