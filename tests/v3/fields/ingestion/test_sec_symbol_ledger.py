"""The dated symbol -> SEC filer ledger: recorded from EDGAR's list, never pinned in code."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.sec import symbol_ledger
from rivus.adapters.sec import xbrl_job as job
from rivus.adapters.sec.constant import XBRL_BOOK_VALUE_PS, XBRL_FETCH_FIELD_ID
from rivus.adapters.sec.symbol_ledger import FilerWindow, SecSymbolLedger
from rivus.adapters.sec.types import SecCompanyFacts
from rivus.adapters.sec.xbrl_client import HttpSecXbrlClient, SecXbrlClient
from rivus.core.infra.storage.base import StorageWriteConflictError
from rivus.core.market_data.fields.ingestion.errors import StaleMethodologySeriesError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope

_DAY = date(2026, 12, 7)
_LATER = date(2027, 3, 1)

# The filer EDGAR shows for each symbol its list had dropped when recording started.
_UNLISTED_CIKS = {
    "ACA": 1739445, "ACVA": 1637873, "ARI": 1467760, "ATKR": 1666138, "AVB": 915912,
    "BKH": 1130464, "BWMN": 1847590, "CBZ": 944148, "EA": 712515, "ELME": 104894,
    "EQR": 906107, "EZRA": 1812727, "HOLX": 859737, "INDV": 1625297, "IPG": 51644,
    "ITGR": 1114483, "KPTI": 1503802, "KVUE": 1944048, "LNAI": 1527728, "LRHC": 1879403,
    "LXFR": 1096056, "LXP": 910108, "MERC": 1333274, "MGPI": 835011, "MSGS": 1636519,
    "NATH": 69733, "NCL": 1923780, "NWE": 1993004, "PAPL": 1938109, "PCRX": 1396814,
    "PLCE": 1041859, "QRVO": 1604778, "RAMP": 733269, "RLYB": 1739410, "ROKU": 1428439,
    "SEE": 1012100, "SSTI": 1351636, "UTZ": 1739566, "WEAV": 1609151,
}  # fmt: skip


def _ledger(root: Path) -> SecSymbolLedger:
    return SecSymbolLedger(LocalStorageBackend(root))


@pytest.mark.parametrize(("symbol", "cik"), sorted(_UNLISTED_CIKS.items()))
def test_a_symbol_gone_before_recording_resolves_to_its_own_filer(
    tmp_path: Path, symbol: str, cik: int
) -> None:
    [window] = _ledger(tmp_path).filers(symbol)
    assert (window.cik, window.filed_from, window.filed_before) == (cik, None, None)


def test_a_recorded_symbol_outlives_its_removal_from_the_list(tmp_path: Path) -> None:
    _ledger(tmp_path).observe({"OLDNAME": 7}, _DAY)
    _ledger(tmp_path).observe({"NEWNAME": 7}, _LATER)
    # the first holder answers for everything filed before it was ever recorded
    for symbol in ("OLDNAME", "NEWNAME"):
        assert _ledger(tmp_path).filers(symbol) == (FilerWindow(7, (), None, None),)
    assert _ledger(tmp_path).filers("NEVER") == ()


@pytest.mark.parametrize("held_since", ("seed", "recorded"))
def test_a_recycled_symbol_splits_into_dated_holders(tmp_path: Path, held_since: str) -> None:
    ledger = _ledger(tmp_path)
    if held_since == "recorded":
        ledger.observe({"ROKU": 1428439}, _DAY)
    ledger.observe({"ROKU": 999}, _LATER)
    ledger.observe({"ROKU": 999}, date(2027, 6, 1))
    assert ledger.filers("ROKU") == (
        FilerWindow(1428439, (), None, _LATER),
        FilerWindow(999, (), _LATER, None),
    )


def test_a_predecessor_belongs_to_its_successor_not_to_the_symbol(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    ledger.observe({"XOM": 2115436, "SYY": 2134688}, _DAY)
    assert ledger.filers("XOM") == (FilerWindow(2115436, (34088,), None, None),)
    assert ledger.filers("SYY") == (FilerWindow(2134688, (96021,), None, None),)
    assert ledger.filers("NWE")[0].predecessors == (73088,)
    ledger.observe({"XOM": 5, "SYY": 6}, _LATER)
    assert [w.predecessors for w in ledger.filers("XOM")] == [(34088,), ()]
    assert [w.predecessors for w in ledger.filers("SYY")] == [(96021,), ()]


def test_departed_sp500_seed_resolves_dated_handoffs_predecessors_and_delisted_ids(
    tmp_path: Path,
) -> None:
    ledger = _ledger(tmp_path)
    # Allergan Inc (850693) -> Allergan plc (1578845, renamed from Actavis plc on 2015-06-15).
    assert ledger.filers("AGN") == (
        FilerWindow(850693, (), None, date(2015, 6, 15)),
        FilerWindow(1578845, (), date(2015, 6, 15), None),
    )
    # Predecessor registrant chains merge into one FilerWindow with predecessor CIKs.
    assert ledger.filers("ESRX") == (FilerWindow(1532063, (885721,), None, None),)
    assert ledger.filers("EVHC") == (FilerWindow(1678531, (1578318,), None, None),)
    assert ledger.filers("WBA") == (FilerWindow(1618921, (104207,), None, None),)
    assert ledger.filers("WRK") == (FilerWindow(1732845, (1636023,), None, None),)
    # Canonical -DELISTED IDs resolve directly without colliding with reused bare tickers.
    assert ledger.filers("ANSS-DELISTED") == (FilerWindow(1013462, (), None, None),)
    assert ledger.filers("INFO-DELISTED") == (FilerWindow(1598014, (), None, None),)
    assert ledger.filers("NFX-DELISTED") == (FilerWindow(912750, (), None, None),)
    assert ledger.filers("NYX-DELISTED") == (FilerWindow(1368007, (), None, None),)
    # Dual-class shares share their parent registrant CIK; reused tickers keep historical CIKs.
    assert ledger.filers("TFCF") == (FilerWindow(1308161, (), None, None),)
    assert ledger.filers("TFCFA") == (FilerWindow(1308161, (), None, None),)
    assert ledger.filers("XL") == (FilerWindow(875159, (), None, None),)
    assert ledger.filers("FRX") == (FilerWindow(38074, (), None, None),)


def _add_seed_row(root: Path, monkeypatch: pytest.MonkeyPatch, row: str) -> None:
    seed = root / "seed.csv"
    seed.write_text(f"{symbol_ledger.SEED_PATH.read_text()}{row}\n")
    monkeypatch.setattr(symbol_ledger, "SEED_PATH", seed)


def test_a_successor_row_leaves_an_earlier_company_its_own_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for cik, day in ((1, _DAY), (2, _LATER), (3, date(2027, 6, 1))):
        _ledger(tmp_path).observe({"REORG": cik}, day)
    _add_seed_row(tmp_path, monkeypatch, "REORG,2,,,reorganisation,3")
    assert _ledger(tmp_path).filers("REORG") == (
        FilerWindow(1, (), None, _LATER),
        FilerWindow(3, (2,), _LATER, None),
    )


@pytest.mark.parametrize(("symbol", "old"), (("ROKU", 1428439), ("REORG", 11)))
def test_a_successor_row_joins_the_two_filers_into_one_holder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, symbol: str, old: int
) -> None:
    ledger = _ledger(tmp_path)
    ledger.observe({symbol: old}, _DAY)
    ledger.observe({symbol: 999}, _LATER)
    assert [w.cik for w in ledger.filers(symbol)] == [old, 999]
    _add_seed_row(tmp_path, monkeypatch, f"{symbol},{old},,,reorganisation,999")
    assert _ledger(tmp_path).filers(symbol) == (FilerWindow(999, (old,), None, None),)


def test_a_predecessor_row_is_never_the_listed_holder(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    ledger = _ledger(tmp_path)
    ledger.observe({"NWE": 1993004}, _DAY)
    assert "sec_symbol_changed_filer" not in caplog.messages
    assert ledger.filers("NWE") == (FilerWindow(1993004, (73088,), None, None),)
    # the successor named by the seed has no row yet: the old filer is still the holder
    ledger.observe({"XOM": 34088}, _DAY)
    assert ledger.filers("XOM") == (FilerWindow(34088, (), None, None),)


def test_every_sighting_advances_last_seen(tmp_path: Path) -> None:
    _ledger(tmp_path).observe({"ABC": 1}, _DAY)
    _ledger(tmp_path).observe({"ABC": 1}, _LATER)
    data, _ = LocalStorageBackend(tmp_path).read_bytes_with_version(symbol_ledger.LEDGER_KEY)
    assert f"ABC,1,{_DAY},{_LATER}," in data.decode()


def test_a_writer_beaten_by_the_same_list_does_not_write_again(tmp_path: Path) -> None:
    class _BeatenBackend(LocalStorageBackend):
        attempts = 0

        def write_bytes_if_match(self, key: str, data: bytes, expected_version: str) -> str:
            self.attempts += 1
            _ledger(tmp_path).observe({"SAME": 1}, _DAY)
            raise StorageWriteConflictError(key)

    backend = _BeatenBackend(tmp_path)
    SecSymbolLedger(backend).observe({"SAME": 1}, _DAY)
    assert backend.attempts == 1


def test_a_write_that_keeps_losing_is_not_swallowed(tmp_path: Path) -> None:
    class _AlwaysLosing(LocalStorageBackend):
        def write_bytes_if_match(self, key: str, data: bytes, expected_version: str) -> str:
            raise StorageWriteConflictError(key)

    with pytest.raises(StorageWriteConflictError):
        SecSymbolLedger(_AlwaysLosing(tmp_path)).observe({"OURS": 2}, _DAY)


def test_a_lost_write_race_keeps_both_publishers_rows(tmp_path: Path) -> None:
    class _RacingBackend(LocalStorageBackend):
        raced = False

        def write_bytes_if_match(self, key: str, data: bytes, expected_version: str) -> str:
            if not self.raced:
                self.raced = True
                _ledger(tmp_path).observe({"THEIRS": 1}, _DAY)
                raise StorageWriteConflictError(key)
            return super().write_bytes_if_match(key, data, expected_version)

    SecSymbolLedger(_RacingBackend(tmp_path)).observe({"OURS": 2}, _DAY)
    assert [w.cik for s in ("THEIRS", "OURS") for w in _ledger(tmp_path).filers(s)] == [1, 2]


def test_fetching_the_ticker_list_records_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = {"0": {"cik_str": 42, "ticker": "abc", "title": "ABC"}}
    session = SimpleNamespace(
        get=lambda url, **_: SimpleNamespace(status_code=200, json=lambda: payload, text="")
    )
    client = HttpSecXbrlClient(
        user_agent="rivus-test ops@rivus-test.io", session=session, ledger=_ledger(tmp_path)
    )
    assert client.resolve_cik("us_equity:abc") == 42
    assert [w.cik for w in _ledger(tmp_path).filers("ABC")] == [42]
    with pytest.raises(KeyError):
        client.resolve_cik("NOPE")
    _ledger(tmp_path).observe({"ABC": 7}, date(2099, 1, 1))
    later = HttpSecXbrlClient(
        user_agent="rivus-test ops@rivus-test.io", session=session, ledger=_ledger(tmp_path)
    )
    monkeypatch.setattr(later, "ticker_cik_map", dict)
    assert later.resolve_cik("ABC") == 7  # the latest holder, not the first


def _companyfacts(equity: float, filed: str) -> SecCompanyFacts:
    def unit(unit_key: str, val: float) -> dict[str, object]:
        entry = {"end": filed, "val": val, "filed": filed, "form": "10-K"}
        return {"units": {unit_key: [{**entry, "start": f"{int(filed[:4]) - 1}{filed[4:]}"}]}}

    us_gaap = {
        "NetIncomeLoss": unit("USD", 100.0),
        "Revenues": unit("USD", 500.0),
        "NetCashProvidedByUsedInOperatingActivities": unit("USD", 50.0),
        "StockholdersEquity": unit("USD", equity),
        "WeightedAverageNumberOfSharesOutstandingBasic": unit("shares", 10.0),
    }
    return cast(SecCompanyFacts, {"facts": {"us-gaap": us_gaap}})


def _run_job(
    monkeypatch: pytest.MonkeyPatch,
    windows: tuple[FilerWindow, ...],
    fetch: Callable[[int], SecCompanyFacts | None],
    stored_fetch_field_id: str | None = None,
    written: dict[str, list[float]] | None = None,
) -> dict[str, list[float]]:
    written = {} if written is None else written
    stored = (
        None
        if stored_fetch_field_id is None
        else SimpleNamespace(fetch_field_id=stored_fetch_field_id)
    )

    def write(_s: object, _i: str, field: str, obs: list, _m: object) -> tuple[None, None]:
        written[field] = [o.value for o in obs]
        return None, None

    monkeypatch.setattr(job, "register_definitions", lambda *_: None)
    monkeypatch.setattr(job, "write_availability", lambda *_: None)
    monkeypatch.setattr(job, "write_field_series", write)
    fake_store = SimpleNamespace(series_exists=lambda *_: True)
    fake_store.with_literal_storage_names = lambda: fake_store
    scope = SimpleNamespace(
        catalog=SimpleNamespace(get_availability=lambda *_: stored),
        store=fake_store,
        instruments=["us_equity:XYZ"],
        start=date(2025, 1, 1),
        end=date(2027, 12, 31),
        write_mode=None,
    )
    client = SimpleNamespace(filers=lambda _: windows, fetch_companyfacts=fetch)
    job.run_sec_xbrl_job(client=cast(SecXbrlClient, client), scope=cast(FieldJobScope, scope))
    return written


def test_each_holder_supplies_only_what_it_filed_while_holding_the_symbol(monkeypatch) -> None:
    switch = date(2027, 1, 1)
    windows = (FilerWindow(1, (3,), None, switch), FilerWindow(2, (), switch, None))
    served = {
        1: [_companyfacts(1000.0, "2026-05-01"), _companyfacts(1111.0, "2027-01-01")],
        2: [_companyfacts(2000.0, "2026-08-01"), _companyfacts(2222.0, "2027-01-01")],
        3: [_companyfacts(3000.0, "2025-05-01"), _companyfacts(3333.0, "2025-08-01")],
    }

    def fetch(cik: int) -> SecCompanyFacts:
        first, second = (c["facts"]["us-gaap"] for c in served[cik])
        merged = {
            tag: {"units": {u: v + second[tag]["units"][u] for u, v in body["units"].items()}}
            for tag, body in first.items()
        }
        return cast(SecCompanyFacts, {"facts": {"us-gaap": merged}})

    written = _run_job(monkeypatch, windows, fetch)
    assert written["xbrl_book_value_ps"] == [300.0, 333.3, 100.0, 222.2]


@pytest.mark.parametrize(
    ("windows", "served"),
    (
        # the new holder of a recycled symbol has filed nothing yet
        ((FilerWindow(1, (), None, _DAY), FilerWindow(2, (), _DAY, None)), 1),
        # a successor with no document of its own keeps its predecessor's history
        ((FilerWindow(2, (1,), None, None),), 1),
    ),
)
def test_a_filer_without_companyfacts_does_not_erase_the_rest(
    monkeypatch: pytest.MonkeyPatch, windows: tuple[FilerWindow, ...], served: int
) -> None:
    facts = _companyfacts(1000.0, "2026-05-01")
    written = _run_job(monkeypatch, windows, lambda cik: facts if cik == served else None)
    assert written["xbrl_book_value_ps"] == [100.0]


def test_a_field_a_filing_cannot_build_is_not_written(monkeypatch: pytest.MonkeyPatch) -> None:
    facts = _companyfacts(1000.0, "2026-05-01")
    del facts["facts"]["us-gaap"]["Revenues"]
    written = _run_job(monkeypatch, (FilerWindow(1, (), None, None),), lambda _: facts)
    assert (written["xbrl_sales_ps"], written["xbrl_book_value_ps"]) == ([], [100.0])


@pytest.mark.parametrize(
    ("stored", "written_fields"),
    (
        (None, set(XBRL_FETCH_FIELD_ID)),
        # the methodology stored before trailing twelve months
        ("us-gaap:StockholdersEquity/us-gaap:WeightedAverageNumberOfSharesOutstandingBasic", set()),
        (XBRL_FETCH_FIELD_ID[XBRL_BOOK_VALUE_PS], {XBRL_BOOK_VALUE_PS}),
    ),
)
def test_a_series_is_appended_to_only_under_the_methodology_it_was_built_with(
    monkeypatch: pytest.MonkeyPatch, stored: str | None, written_fields: set[str]
) -> None:
    facts = _companyfacts(1000.0, "2026-05-01")
    written: dict[str, list[float]] = {}
    refused = nullcontext() if stored is None else pytest.raises(StaleMethodologySeriesError)
    with refused:
        _run_job(monkeypatch, (FilerWindow(1, (), None, None),), lambda _: facts, stored, written)
    assert set(written) == written_fields
