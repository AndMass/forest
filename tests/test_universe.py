from pathlib import Path

import pytest

from forest.data import universe
from forest.data.universe import UNIVERSE_COLUMNS, fetch_universe, parse_euronext_csv

FIXTURE = Path(__file__).parent / "fixtures" / "euronext_milan_sample.csv"


@pytest.fixture
def sample_text() -> str:
    # Read as plain utf-8 so the BOM stays in the text, as in Euronext's response.
    return FIXTURE.read_text(encoding="utf-8")


def test_parse_keeps_only_eur_shares_of_the_market(sample_text):
    df = parse_euronext_csv(sample_text)
    assert list(df.columns) == UNIVERSE_COLUMNS
    assert set(df["symbol"]) == {
        "A2A",
        "ABT",
        "ACE",
        "AC5",
        "AEDES",
        "AEF",
        "ADB",
        "ARN",
        "NEXI",
        "WBDR",
    }
    assert (df["market"] == "Euronext Milan").all()
    assert (df["currency"] == "EUR").all()


def test_parse_drops_metadata_rows(sample_text):
    df = parse_euronext_csv(sample_text)
    assert "European Equities" not in set(df["name"])
    assert (df["isin"] != "").all()


def test_parse_drops_warrants_but_keeps_savings_shares(sample_text):
    df = parse_euronext_csv(sample_text)
    assert "DEX29" not in set(df["symbol"])
    assert "WBDR" in set(df["symbol"])  # "WEBUILD RSP": starts with W but is not a warrant


def test_parse_drops_other_currencies(sample_text):
    assert "FCO" not in set(parse_euronext_csv(sample_text)["symbol"])


def test_parse_handles_bom_and_sorts_by_symbol(sample_text):
    assert sample_text.startswith("\ufeff")
    df = parse_euronext_csv(sample_text)
    assert df["symbol"].tolist() == sorted(df["symbol"])
    assert df.index.tolist() == list(range(len(df)))


def test_parse_drops_duplicate_isins(sample_text):
    duplicated = (
        sample_text + 'A2A BIS;IT0001233417;A2AB;"Euronext Milan";EUR;1;1;1;1;x;CET;1;1;1;x\n'
    )
    df = parse_euronext_csv(duplicated)
    assert (df["isin"] == "IT0001233417").sum() == 1


def test_parse_rejects_unexpected_format():
    with pytest.raises(ValueError, match="missing columns"):
        parse_euronext_csv("Name;Code\nA2A;A2A\n")


def test_fetch_rejects_unknown_market():
    with pytest.raises(ValueError, match="Unknown market"):
        fetch_universe("euronext_growth_milan")


class _FakeResponse:
    def __init__(self, text: str):
        self.text = text
        self.encoding = None

    def raise_for_status(self) -> None:
        pass


def test_fetch_asks_for_the_market_mic_and_parses(monkeypatch, sample_text):
    calls = []

    def fake_post(url, params, **kwargs):
        calls.append(params)
        return _FakeResponse(sample_text)

    monkeypatch.setattr(universe.requests, "post", fake_post)
    df = fetch_universe("euronext_milan")
    assert calls == [{"mics": "MTAA"}]
    assert len(df) == 10


def test_fetch_fails_on_empty_list(monkeypatch):
    header = "Name;ISIN;Symbol;Market;Currency\n"
    monkeypatch.setattr(universe.requests, "post", lambda *a, **k: _FakeResponse(header))
    with pytest.raises(RuntimeError, match="empty"):
        fetch_universe("euronext_milan")
