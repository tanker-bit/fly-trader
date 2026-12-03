import pandas as pd

from broker.availability import MAX_CONSECUTIVE_ERRORS, load_cache, run_check, to_game_symbol, todo, universe_symbols
from broker.game_quotes import ApiError, NotOffered


def test_symbol_conversion():
    assert to_game_symbol("brk-b") == "BRK.B" and to_game_symbol("AAPL") == "AAPL"


def look(g):
    if g == "BRK.B":
        return {"exchange": "NYSE"}
    if g == "ZZZZ":
        raise NotOffered("no")
    return {"exchange": "NASDAQ"}


def test_run_saves_yes_no_and_resumes(tmp_path):
    f = tmp_path / "a.csv"
    r = run_check(["AAPL", "BRK-B", "ZZZZ"], look, f, now=lambda: "t", log=lambda *_: None)
    assert (r["yes"], r["no"], r["unknown"], r["stopped"]) == (2, 1, 0, False)
    c = load_cache(f)
    assert dict(zip(c.symbol, c.status)) == {"AAPL": "yes", "BRK-B": "yes", "ZZZZ": "no"}
    assert c.set_index("symbol").loc["BRK-B", "game_symbol"] == "BRK.B"
    assert todo(["AAPL", "NEW"], c) == ["NEW"]


def test_failed_calls_are_unknown_never_no_and_five_in_a_row_stop(tmp_path):
    f = tmp_path / "a.csv"

    def bad(g):
        raise ApiError("403")
    syms = [f"S{i}" for i in range(20)]
    r = run_check(syms, bad, f, log=lambda *_: None)
    assert r["stopped"] and r["unknown"] == MAX_CONSECUTIVE_ERRORS and r["no"] == 0
    c = load_cache(f)
    assert set(c.status) == {"unknown"} and len(c) == MAX_CONSECUTIVE_ERRORS
    assert todo(syms, c)[0] == "S5"                         # unknowns are not asked again unless --retry-unknown
    # a later good run overwrites an unknown
    run_check(["S0"], look, f, log=lambda *_: None)
    assert dict(zip(load_cache(f).symbol, load_cache(f).status))["S0"] == "yes"


def test_one_error_between_good_answers_does_not_stop(tmp_path):
    n = {"i": 0}

    def flaky(g):
        n["i"] += 1
        if n["i"] % 3 == 0:
            raise ApiError("blip")
        return {"exchange": "NYSE"}
    r = run_check([f"S{i}" for i in range(12)], flaky, tmp_path / "a.csv", log=lambda *_: None)
    assert not r["stopped"] and r["unknown"] == 4


def test_universe_symbols_filters_dead_and_untradable(tmp_path):
    p = tmp_path / "l.csv"
    pd.DataFrame({"symbol": ["A", "B", "C"], "last": ["2026-11-20", "2026-11-19", "2020-01-01"], "tradable_days": [10, 0, 50]}).to_csv(p, index=False)
    assert universe_symbols(p) == ["A"]


def test_tickers_that_look_like_missing_values_are_kept(tmp_path):
    p = tmp_path / "l.csv"
    pd.DataFrame({"symbol": ["NA", "NAN", "A", ""], "last": ["2026-11-20"] * 4, "tradable_days": [10, 10, 10, 10]}).to_csv(p, index=False)
    assert universe_symbols(p) == ["A", "NA", "NAN"]
