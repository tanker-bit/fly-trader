import pytest

from accounts.instruments import FORBIDDEN_ETFS, Universe, is_core
from accounts.leverage import is_leveraged, split_etfs


@pytest.mark.parametrize("sym,name", [
    ("AALG", "Leverage Shares 2X Long AAL Daily ETF"), ("NVDS", "Tradr 1.5X Short NVDA Daily ETF"),
    ("SMHD", "MicroSectors -3x Short Semiconductor ETNs"), ("AIQU", "MicroSectors 3? Long Artificial Intelligence (AI) ETNs"),
    ("BNKU", "MicroSectors U.S. Big Banks 3 Leveraged ETNs due February 17, 2045"), ("AGQ", "ProShares Ultra Silver"),
    ("SDD", "ProShares UltraShort SmallCap600"), ("SMDD", "UltraPro Short MidCap400"), ("SUIL", "2x Sui ETF"),
    ("RSSB", "Return Stacked Global Stocks & Bonds ETF"), ("NTSX", "WisdomTree U.S. Efficient Core Fund"),
    ("BTGD", "STKd 100% Bitcoin & 100% Gold ETF"), ("NVYY", "GraniteShares YieldBOOST NVDA ETF"),
    ("MSOX", "AdvisorShares MSOS Daily Leveraged ETF"), ("SQQQ", ""), ("NEWX", ""),
])
def test_leveraged_funds_are_blocked(sym, name):
    assert is_leveraged(sym, name)


@pytest.mark.parametrize("sym,name", [
    ("SH", "ProShares Short S&P500"), ("TSLS", "Direxion Daily TSLA Bear 1X ETF"), ("ANSS", "Leverage Shares 1X Short Anthropic Daily ETF"),
    ("SVXY", "ProShares Short VIX Short Term Futures ETF"), ("JPST", "JPMorgan Ultra-Short Income ETF"),
    ("VUSB", "Vanguard Ultra-Short Bond ETF"), ("UAPR", "Innovator U.S. Equity Ultra Buffer ETF - April"),
    ("LVLN", "State Street SPDR S&P Leveraged Loan ETF"), ("SPY", "SPDR S&P 500 ETF Trust"),
    ("FNGS", "MicroSectors FANG  ETNs due January 8, 2038"), ("NOBL", "ProShares S&P 500 Dividend Aristocrats ETF"),
])
def test_unleveraged_funds_are_allowed(sym, name):
    assert not is_leveraged(sym, name)


def test_inverse_and_volatility_are_tradable_when_listed_but_never_core():
    u = Universe(stocks=["AAPL"], etfs=["SH", "VXX", "SQQQ"])
    assert "SH" in u and "VXX" in u and "SQQQ" not in u
    assert not is_core("SH") and not is_core("VXX")
    assert {"SH", "VXX"}.isdisjoint(FORBIDDEN_ETFS)


def test_split_etfs(tmp_path):
    p = tmp_path / "u.csv"
    p.write_text("symbol,exchange,name,etf\nA,NYSE,Agilent,False\nSH,NYSE,ProShares Short S&P500,True\n"
                 "SSO,NYSE,ProShares Ultra S&P500,True\n", encoding="utf-8")
    assert split_etfs(p) == (["SH"], ["SSO"])
