import pytest

from broker.game_quotes import ApiError, Limiter, NotOffered, get_quote


class R:
    def __init__(self, js, status=200):
        self._js, self.status_code = js, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._js


class Q:
    @staticmethod
    def stock_exchange(s):
        return ("ex", s)

    @staticmethod
    def stock_quote(s):
        return ("q", s)


class Sess:
    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def post(self, url, data=None):
        self.calls.append(data)
        return self.answers[data[0]]


def test_offered_symbol_returns_a_quote_without_any_yahoo_call():
    s = Sess({"ex": R({"data": {"readStock": {"exchange": "NASDAQ", "description": "Apple"}}}),
              "q": R({"data": {"readStock": {"technical": {"bidPrice": "10.0", "askPrice": 10.1, "lastPrice": 10.05, "volume": 5000}}}})})
    q = get_quote(s, "u", Q, "aapl")
    assert (q.symbol, q.exchange, q.bid, q.ask, q.last, q.volume) == ("AAPL", "NASDAQ", 10.0, 10.1, 10.05, 5000)
    assert [c[0] for c in s.calls] == ["ex", "q"]


def test_unknown_symbol_is_not_offered_but_a_broken_call_is_an_api_error():
    s = Sess({"ex": R({"data": {"readStock": None}, "errors": [{"message": "not found"}]})})
    with pytest.raises(NotOffered, match="not found"):
        get_quote(s, "u", Q, "ZZZZ")
    with pytest.raises(NotOffered):
        get_quote(Sess({"ex": R({"data": {"readStock": {"exchange": None}}})}), "u", Q, "X")
    with pytest.raises(ApiError):
        get_quote(Sess({"ex": R({}, status=403)}), "u", Q, "AAPL")


def test_limiter_spaces_calls():
    t, slept = [0.0], []

    def sleep(x):
        slept.append(x)
        t[0] += x
    lim = Limiter(2.0, clock=lambda: t[0], sleep=sleep)
    lim.wait(); lim.wait(); lim.wait()
    assert slept == [2.0, 2.0]
