"""Run: python -m pytest tests/test_fetch_us_sec.py -q"""
import json

import pandas as pd

from experiments.fetch_us_sec import build_sectors, fetch_sic, parse_company_tickers, parse_submissions, sic_to_sector


def test_sic_buckets():
    cases = {2834: "Health Care", 3674: "Information Technology", 7372: "Information Technology", 6022: "Financials", 6798: "Real Estate",
             6770: "unknown", 1311: "Energy", 2911: "Energy", 4911: "Utilities", 4813: "Communication Services", 4512: "Industrials",
             5411: "Consumer Staples", 5812: "Consumer Discretionary", 3711: "Consumer Discretionary", 3721: "Industrials",
             2000: "Consumer Staples", 1040: "Materials", 2821: "Materials", 3571: "Information Technology", 8000: "Health Care"}
    for sic, want in cases.items():
        assert sic_to_sector(sic) == want, (sic, sic_to_sector(sic), want)
    assert sic_to_sector("") == "unknown" and sic_to_sector(None) == "unknown" and sic_to_sector("abc") == "unknown"


def test_parse_company_tickers_and_submissions():
    raw = json.dumps({"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple"}, "1": {"cik_str": 1067983, "ticker": "brk-b", "title": "B"}})
    assert parse_company_tickers(raw) == {"AAPL": 320193, "BRK-B": 1067983}
    s = parse_submissions(json.dumps({"sic": "3571", "sicDescription": "Electronic Computers", "name": "Apple Inc."}))
    assert s == dict(sic="3571", sic_description="Electronic Computers", name="Apple Inc.")
    assert parse_submissions(json.dumps({}))["sic"] == ""


class FakeClient:
    def __init__(self):
        self.calls = []

    def get(self, url):
        self.calls.append(url)
        if "0000000404" in url:
            return None
        cik = int(url.rsplit("CIK", 1)[1][:10])
        return json.dumps({"sic": str(2834 if cik % 2 else 3674), "sicDescription": "x", "name": f"Co{cik}"}).encode()


def test_fetch_sic_is_resumable_and_handles_404(tmp_path):
    p = tmp_path / "sic.csv"
    c = FakeClient()
    df = fetch_sic(c, [1, 2, 404, 1], p, flush_every=2, say=lambda *a: None)
    assert len(c.calls) == 3 and set(df.cik) == {1, 2, 404} and df.set_index("cik").loc[404, "sic"] == ""
    c2 = FakeClient()
    df2 = fetch_sic(c2, [1, 2, 3], p, flush_every=2, say=lambda *a: None)
    assert len(c2.calls) == 1 and set(df2.cik) == {1, 2, 3, 404}                  # only the new one is fetched


def test_build_sectors_prefers_gics_then_sic_then_unknown():
    sic = pd.DataFrame(dict(cik=[1, 2], sic=["2834", "3674"], sic_description=["", ""], name=["", ""]))
    out = build_sectors(["AAA", "BBB", "CCC", "DDD"], {"AAA": 1, "BBB": 2, "CCC": 9}, sic, {"AAA": "Financials"}).set_index("symbol")
    assert out.loc["AAA", "sector"] == "Financials" and out.loc["AAA", "source"] == "gics"
    assert out.loc["BBB", "sector"] == "Information Technology" and out.loc["BBB", "source"] == "sic"
    assert out.loc["CCC", "sector"] == "unknown" and out.loc["DDD", "source"] == "none"
