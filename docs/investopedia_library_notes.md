# Notes from reading dchrostowski/investopedia_simulator_api (V2)

Read from the files investopedia_api.py, api_models.py, trade_common.py (user-supplied). Not run yet.

- Login: `InvestopediaApi({"username","password"}, game_name=None)`; Node.js (auth.js) does the browser login. Flat imports: the library folder must be on sys.path.
- Default portfolio is `portfolios[0]`; which game that is is not controlled. `change_portfolio` is buggy for game_id / portfolio_id (compares wrong fields, returns inside the loop): only `game_name` works.
- Quotes: `get_stock_quote(sym)` makes 3 Investopedia calls plus one call to Yahoo (query1.finance.yahoo.com) for the previous close, so a Yahoo failure or a symbol Yahoo spells differently (BRK.B vs BRK-B) breaks a quote. `last` is the ASK, not the last trade. Rate limit in the library: 6 calls per 20 s (about 1,000 symbols per hour).
- Unknown symbol: not handled, the call raises (KeyError etc.). Treat any exception as "not available" in the availability check, but re-check once to rule out a rate-limit or network error.
- Orders: `StockTrade(portfolio_id, symbol, quantity, TransactionType.BUY/SELL, order_limit, expiration)`; `validate()` then `execute()`. Errors are only WARNINGS (nothing raised), so after execute check `_executed`. No order id is returned: confirm through the open orders list / portfolio refresh.
- BUG: `OrderLimit.LIMIT(price)` and `STOP(price)` do `int(price)`: whole dollars only, so limit orders at cents are impossible. Use MARKET orders only (default), expiry END_OF_DAY.
- `Portfolio.open_orders` (active ones), `Portfolio.refresh()`, `LongPosition.sell()` (validates and executes immediately: never call it from the probe).
- Plain-text credentials in credentials.json: use a password that is not used anywhere else; the file stays on the Pi, never in git.

## Login findings (after reading session_singleton.py and auth.js)
- The account signs in with an EMAILED CODE, no password, so the library's own login (auth.js types a password into a headless browser) cannot work.
- The library keeps its login in `auth.json` in the CURRENT folder (relative path): the OIDC token response (access_token, refresh_token, expires_in).
- As written it renews the token on EVERY Session() call (several times per quote) and, when a renewal fails, deletes auth.json and tries a headless
  password login, whose error message prints the username AND password.
- Our fix (broker/session_guard.py): renew only when 60% of the token lifetime has passed; a rejected session raises SessionExpired and deletes nothing.
- One manual login: `node login_once.mjs` in the library folder (visible browser, you enter the email code, auth.json is saved). auth.json = a login: keep private.
- Unknown until tested: how long the refresh token lasts. If it expires after hours of inactivity, a daily Pi run needs a fresh manual login each day.
- Keep auth.json on ONE machine at a time (each renewal replaces the tokens in the file).

## Update: the site now uses cookie auth (found with login_once.mjs on 2026-11-25)
- Login is Keycloak with an emailed code. The site's own backend `POST https://www.investopedia.com/simulator/api/auth/token` (no body) answers 200 with
  {accessToken, idToken, expiresIn: 300} when the browser holds the session cookies (`kc_rt`, httpOnly, path /simulator, about 7 days; KEYCLOAK_IDENTITY ~30 days),
  else 401. The library's old Keycloak refresh_token flow (auth.json) does not match this and is replaced by broker/session_guard.py.
- The same request from plain Node/Python with the cookies copied answers 402 (bot protection): do not copy cookies out of the browser.
- Design: broker/token_keeper.mjs keeps one real browser window logged in (saved profile ./browser_profile) and writes access_token.json every 4 minutes;
  Python only reads that file. Daily use: start token_keeper, enter the emailed code if asked, run the program, Ctrl+C.
- Still unknown: whether the library's GraphQL calls (portfolio, quotes, orders) work with this token and the current API URL; the probe tests this.
- Terms of service: still unchecked.

## Update 2: Cloudflare blocks plain Python (probe, 2026-11-25)
- `POST https://api.investopedia.com/simulator/graphql` from Python requests (valid token) -> 403 "Forbidden" from Cloudflare. The user's own logged-in
  browser window is let in, and Edge with the saved ./browser_profile stays logged in (no new code needed).
- Design now: broker/token_keeper.mjs is a local bridge (127.0.0.1:8765, secret in bridge_key.txt). It forwards the library's calls through the
  logged-in window with fetch(); broker/session_guard.py swaps the library's Session for BridgeSession. Read-only by default: the bridge refuses
  submit/cancel trade calls unless started with --allow-orders. We do NOT impersonate a browser or evade the protection.
- Terms of service: could not be retrieved with the available tools; the user chose to proceed. Risk: the account could be restricted by Investopedia.

## Update 3: first real probe through the bridge (2026-11-25)
- Portfolio read works: game "Investopedia Trading Game" (public, id 586682), portfolio 12732208, $100,000 cash, no positions, no open orders.
- The library's get_stock_quote fails: (1) its direct Yahoo previous-close call from Python gets HTTP 429; (2) `KeyError 'exchange'` = the game does not
  know the symbol (ZZZZ, RY.TO and BRK-B). BRK.B got past the game's check, so the game spells it with a DOT.
- Fix: broker/game_quotes.py uses only the game's own stock_exchange and stock_quote calls (no Yahoo) through the bridge; "offered" = the game names an exchange.
