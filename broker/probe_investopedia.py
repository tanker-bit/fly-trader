r"""V2: READ-ONLY probe of the Investopedia simulator library. Run it on the machine that runs token_keeper.mjs (your PC for now).

    (window 1, in the library folder, leave running)   node token_keeper.mjs        <- log in by hand with your email code once
    python -m broker.probe_investopedia --lib-dir D:\github\investopedia_simulator_api
    python -m broker.probe_investopedia ... --game-name "Investopedia Trading Game" --symbols AAPL,SPY,ZZZZ

It logs in, lists every portfolio the account has (game name, id, account value, cash, buying power, positions, open orders), then looks up a
quote for each symbol and prints what the game reports: name, exchange, bid, ask, last, volume, and how long the lookup took. A symbol the
game does not offer shows as NO (the game names no exchange for it). Quotes use only the game's own calls (broker/game_quotes.py), not Yahoo.
It NEVER places, validates or cancels a trade and never touches the portfolio reset: it does not even import the trade classes.
It uses the token that token_keeper.mjs keeps fresh (broker/session_guard.py): no password is needed or stored, and if the token
is missing or expired it stops with a message instead of logging in again.
Writes probe_out.json next to where you run it (portfolios + quotes + errors). Paste the printed output back.
The library does its own rate limiting (6 quote lookups per 20 seconds), so 10 symbols take about half a minute.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

DEFAULT_SYMBOLS = ["AAPL", "SPY", "VTI", "BRK.B", "BRK-B", "ZZZZ", "RY.TO", "SIRI", "AMC", "TSLA"]


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def describe_portfolio(p) -> dict:
    return dict(game_name=p.game_name, game_id=p.game_id, portfolio_id=p.portfolio_id, account_value=_num(p.account_value),
                cash=_num(p.cash), buying_power=_num(p.buying_power), long_positions=len(p.stock_portfolio),
                short_positions=len(p.short_portfolio), option_positions=len(p.option_portfolio), open_orders=len(p.open_orders),
                positions=[dict(symbol=x.symbol, quantity=int(x.quantity)) for x in p.stock_portfolio])


def describe_quote(q) -> dict:
    return dict(symbol=q.symbol, name=q.name, exchange=q.exchange, bid=_num(q.bid), ask=_num(q.ask), last=_num(q.last),
                volume=int(q.volume) if q.volume is not None else None)


def run_probe(portfolios, get_quote, symbols, sleep=time.sleep, clock=time.time) -> dict:
    """portfolios: list of library Portfolio objects. get_quote(symbol) -> StockQuote. Returns {'portfolios': [...], 'quotes': [...]}."""
    out = {"portfolios": [describe_portfolio(p) for p in portfolios], "quotes": []}
    for s in symbols:
        t0 = clock()
        try:
            rec = dict(asked=s, ok=True, **describe_quote(get_quote(s)))
        except Exception as e:                                   # unknown symbol, site change, rate limit, Yahoo error ...
            rec = dict(asked=s, ok=False, error=f"{type(e).__name__}: {e}"[:300])
        rec["secs"] = round(clock() - t0, 2)
        out["quotes"].append(rec)
    return out


def format_report(res: dict) -> str:
    L = ["", "portfolios:"]
    for p in res["portfolios"]:
        L.append(f"  [{p['game_name']}] game {p['game_id']} portfolio {p['portfolio_id']}: value {p['account_value']}, cash {p['cash']}, "
                 f"buying power {p['buying_power']}, long {p['long_positions']}, short {p['short_positions']}, options {p['option_positions']}, "
                 f"open orders {p['open_orders']}")
        for x in p["positions"][:15]:
            L.append(f"      {x['symbol']:<8}{x['quantity']:>8}")
    L += ["", f"{'asked':<8}{'ok':<5}{'symbol':<8}{'exchange':<10}{'bid':>10}{'ask':>10}{'last':>12}{'volume':>12}{'secs':>7}  name / error"]
    for q in res["quotes"]:
        if q["ok"]:
            L.append(f"{q['asked']:<8}{'yes':<5}{q['symbol']:<8}{str(q['exchange']):<10}{q['bid']!s:>10}{q['ask']!s:>10}{q['last']!s:>12}"
                     f"{q['volume']!s:>12}{q['secs']:>7}  {q['name']}")
        else:
            L.append(f"{q['asked']:<8}{'NO':<5}{'':<8}{'':<10}{'':>10}{'':>10}{'':>12}{'':>12}{q['secs']:>7}  {q['error']}")
    return "\n".join(L)


def diagnose_api(session, url, payload, show=300) -> str:
    """One raw read-only call to the library's API address: what status, content type and first characters come back (the token is never printed)."""
    try:
        r = session.post(url, data=payload)
    except Exception as e:
        return f"call to {url} failed: {type(e).__name__}: {str(e)[:200]}"
    body = (r.text or "")[:show].replace("\n", " ")
    return (f"call to {url}: status {r.status_code}, content-type {r.headers.get('content-type')}, server {r.headers.get('server')}, "
            f"{len(r.text or '')} characters; start of body: {body!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lib-dir", required=True, help="folder of the cloned investopedia_simulator_api (the one with investopedia_api.py)")
    ap.add_argument("--game-name", default=None)
    ap.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    ap.add_argument("--out", default="probe_out.json")
    ap.add_argument("--per-minute", type=int, default=30, help="most calls to the game per minute")
    a = ap.parse_args()
    out_path = Path(a.out).resolve()                    # the guard changes into the library folder, so fix the output path first
    from broker.session_guard import DUMMY_CREDENTIALS, prepare_session
    prepare_session(a.lib_dir)
    from investopedia_api import InvestopediaApi        # noqa: E402  (only the api class; no trade classes are used)
    from constants import API_URL                       # noqa: E402
    from queries import Queries                         # noqa: E402
    from session_singleton import Session               # noqa: E402  (already patched by prepare_session)
    print(diagnose_api(Session.login(DUMMY_CREDENTIALS), API_URL, Queries.read_user_portfolios()))
    api = InvestopediaApi(DUMMY_CREDENTIALS, game_name=a.game_name) if a.game_name else InvestopediaApi(DUMMY_CREDENTIALS)
    print(f"portfolio the library would trade in: [{api.portfolio.game_name}] id {api.portfolio.portfolio_id}")
    from broker.game_quotes import Limiter, get_quote
    lim = Limiter(60.0 / max(1, a.per_minute))
    res = run_probe(api.portfolios, lambda sym: get_quote(Session.login(DUMMY_CREDENTIALS), API_URL, Queries, sym, lim),
                    [s.strip() for s in a.symbols.split(",") if s.strip()])
    res["default_portfolio_id"] = api.portfolio.portfolio_id
    print(format_report(res))
    out_path.write_text(json.dumps(res, indent=1))
    print(f"\nwritten to {out_path}. No orders were placed.")


if __name__ == "__main__":
    main()
