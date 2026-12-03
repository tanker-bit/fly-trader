"""Quote and availability lookup against the game, through the browser bridge, WITHOUT the library's Yahoo call.

The library's get_stock_quote also asks Yahoo for the previous close straight from Python; Yahoo answers 429 (too many requests) and the whole
quote fails. We use only the game's own two calls (stock_exchange, stock_quote) and take previous closes from our own price data instead.
A symbol is OFFERED by the game when the game's answer names an exchange for it; otherwise NotOffered is raised (so a probe or an availability
check can record 'no'). Network, bridge or format problems raise ApiError instead, which must not be cached as 'not offered'.
"""
from __future__ import annotations

import time
from dataclasses import dataclass


class NotOffered(Exception):
    pass


class ApiError(Exception):
    pass


@dataclass
class GameQuote:
    symbol: str
    name: str
    exchange: str
    bid: float | None
    ask: float | None
    last: float | None
    volume: int | None


class Limiter:
    """At most one call every `min_gap` seconds (the library allowed 6 quotes per 20 s; this is gentler: 30 calls a minute by default)."""

    def __init__(self, min_gap=2.0, clock=time.monotonic, sleep=time.sleep):
        self.min_gap, self.clock, self.sleep, self._t = min_gap, clock, sleep, None

    def wait(self):
        now = self.clock()
        if self._t is not None and now - self._t < self.min_gap:
            self.sleep(self.min_gap - (now - self._t))
        self._t = self.clock()


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _post(session, url, payload):
    try:
        r = session.post(url, data=payload)
        r.raise_for_status()
        return r.json()
    except Exception as e:                                   # bridge down, 4xx/5xx, not json ...
        raise ApiError(f"{type(e).__name__}: {str(e)[:200]}") from e


def lookup_exchange(session, api_url, queries, symbol, limiter=None) -> dict:
    """One call: -> the game's readStock dict (has 'exchange') or NotOffered / ApiError."""
    sym = symbol.strip().upper()
    (limiter or Limiter(0)).wait()
    ex = _post(session, api_url, queries.stock_exchange(sym))
    rs = (ex.get("data") or {}).get("readStock")
    if not rs or not rs.get("exchange"):
        why = "; ".join(str(e.get("message", e))[:80] for e in (ex.get("errors") or [])[:2])
        raise NotOffered(f"{sym}: the game names no exchange for it" + (f" ({why})" if why else ""))
    return rs


def get_quote(session, api_url, queries, symbol, limiter=None) -> GameQuote:
    sym = symbol.strip().upper()
    lim = limiter or Limiter(0)
    rs = lookup_exchange(session, api_url, queries, sym, lim)
    lim.wait()
    q = _post(session, api_url, queries.stock_quote(sym))
    t = (((q.get("data") or {}).get("readStock") or {}).get("technical")) or {}
    vol = _num(t.get("volume"))
    return GameQuote(symbol=sym, name=str(rs.get("description") or ""), exchange=str(rs["exchange"]), bid=_num(t.get("bidPrice")),
                     ask=_num(t.get("askPrice")), last=_num(t.get("lastPrice")), volume=int(vol) if vol is not None else None)
