"""Run: python -m pytest tests/test_fetch_us_fundamentals.py -q"""
import json

import pandas as pd
import pytest

from env import fundamentals as fnd
from experiments.fetch_us_fundamentals import process_cik, run
from tests.test_fundamentals import company_json


class FakeClient:
    def __init__(self, sec_dir):
        self.sec = sec_dir
        self.calls = []

    def fetch_companyfacts(self, cik):
        self.calls.append(cik)
        if cik == 404:
            return None
        if cik == 500:
            raise RuntimeError("boom")
        if cik == 403:
            raise fnd.SecBlocked("blocked")
        p = self.sec / "raw" / f"CIK{cik:010d}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(company_json() if cik != 7 else {"facts": {}}))
        return p


def test_events_built_raw_deleted_and_resumable(tmp_path):
    c = FakeClient(tmp_path)
    assert process_cik(c, tmp_path, 1) == "events"
    assert (tmp_path / "events" / "CIK0000000001_lag1_v2.pkl").exists() and not (tmp_path / "raw" / "CIK0000000001.json").exists()
    assert process_cik(c, tmp_path, 1) == "cached" and c.calls == [1]
    ev = fnd.events_for_cik(tmp_path, 1)
    assert ev is not None and len(ev) > 0


def test_keep_raw_flag_keeps_the_file(tmp_path):
    c = FakeClient(tmp_path)
    process_cik(c, tmp_path, 2, keep_raw=True)
    assert (tmp_path / "raw" / "CIK0000000002.json").exists()


def test_no_facts_company_is_recorded_so_it_is_not_asked_again(tmp_path):
    c = FakeClient(tmp_path)
    assert process_cik(c, tmp_path, 404) == "none" and process_cik(c, tmp_path, 7) == "none"
    assert process_cik(c, tmp_path, 404) == "cached" and c.calls.count(404) == 1


def test_errors_are_reported_not_cached_and_a_403_stops_everything(tmp_path):
    c = FakeClient(tmp_path)
    assert process_cik(c, tmp_path, 500) == "error" and process_cik(c, tmp_path, 500) == "error" and c.calls.count(500) == 2
    with pytest.raises(fnd.SecBlocked):
        process_cik(c, tmp_path, 403)


def test_run_dedupes_ciks_and_counts(tmp_path):
    c = FakeClient(tmp_path)
    out = run(c, tmp_path, [1, 1, 2, 404, 500], workers=2, say=lambda *a: None)
    assert out == {1: "events", 2: "events", 404: "none", 500: "error"} and c.calls.count(1) == 1
