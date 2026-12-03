import re
from pathlib import Path
from types import SimpleNamespace as NS

from broker.probe_investopedia import diagnose_api, format_report, run_probe


def pf():
    return NS(game_name="G", game_id=1, portfolio_id=7, account_value="100000.5", cash="90000", buying_power="90000",
              stock_portfolio=[NS(symbol="AAPL", quantity=3)], short_portfolio=[], option_portfolio=[], open_orders=[1])


def test_probe_reports_ok_and_failures_without_stopping():
    def get_quote(s):
        if s == "ZZZZ":
            raise KeyError("readStock")
        return NS(symbol=s, name=s + " Inc", exchange="NASDAQ", bid="1.0", ask="1.1", last=1.05, volume=1000)
    t = iter(range(0, 100, 2))
    res = run_probe([pf()], get_quote, ["AAPL", "ZZZZ"], clock=lambda: next(t))
    assert [q["ok"] for q in res["quotes"]] == [True, False]
    assert res["quotes"][1]["error"].startswith("KeyError")
    assert res["portfolios"][0]["positions"] == [{"symbol": "AAPL", "quantity": 3}]
    txt = format_report(res)
    assert "AAPL" in txt and "NO" in txt and "open orders 1" in txt


def test_probe_source_cannot_trade_or_leak_credentials():
    src = Path("broker/probe_investopedia.py").read_text()
    code = re.sub(r'""".*?"""', "", src, flags=re.S)
    for bad in ("StockTrade", "OptionTrade", "TradeNot", ".execute(", ".validate(", ".sell(", ".cover(", ".cancel(", "reset", "trade_common"):
        assert bad not in code, bad
    assert "print(creds" not in code and "credentials" not in code.replace("DUMMY_CREDENTIALS", "") and "out.json" not in code.replace("probe_out.json", "")


def test_diagnose_reports_status_and_hides_nothing_but_is_short():
    class R:
        status_code, text, headers = 402, "x" * 1000, {"content-type": "text/html", "server": "cloudflare"}

    class S:
        def post(self, url, data):
            return R()
    out = diagnose_api(S(), "https://api.example/graphql", "q")
    assert "status 402" in out and "cloudflare" in out and "1000 characters" in out and len(out) < 600

    class Bad:
        def post(self, url, data):
            raise ConnectionError("boom")
    assert "ConnectionError" in diagnose_api(Bad(), "u", "q")
