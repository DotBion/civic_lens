"""Offline tests for the shared NYC data layer."""

import pandas as pd
import pytest

from civic_lens import nyc_data


def test_escape_soql_literal_neutralizes_quotes():
    assert nyc_data.escape_soql_literal("Hell's Kitchen") == "Hell''s Kitchen"


def test_denial_clause_escapes_injected_quotes():
    """A crafted borough value must not be able to close the string literal."""
    clause = nyc_data.build_requests_query("safety", borough="Brooklyn")["where"]
    assert "boro = '3'" in clause

    injected = nyc_data.escape_soql_literal("1' OR 1=1 --")
    assert "''" in injected
    assert injected.count("'") % 2 == 0


def test_requests_query_omits_borough_when_unknown():
    where = nyc_data.build_requests_query("safety", borough="Atlantis")["where"]
    assert "boro =" not in where


def test_requests_query_orders_by_newest_publication():
    assert nyc_data.build_requests_query("safety")["order"] == "publication DESC"


def test_denial_clause_rejects_unknown_category():
    with pytest.raises(ValueError):
        nyc_data.build_denial_clause(("imaginary",))


def test_denial_clause_covers_explicit_funding_refusals():
    """The original filter missed the register's most common refusal wordings."""
    clause = nyc_data.build_denial_clause(("not_funded",))
    for wording in ("fiscal constraints", "funds are insufficient", "Unable to prioritize"):
        assert wording in clause


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("Unable to prioritize this request.", "not_funded"),
        ("Due to fiscal constraints, the availability of funds is uncertain.", "not_funded"),
        ("Further study by the agency of this request is needed.", "deferred"),
        ("It is recommended that this request be brought to the attention of your "
         "Elected Officials.", "deflected"),
        ("The agency will fund this request.", "other"),
        (None, "other"),
    ],
)
def test_classify_response(response, expected):
    assert nyc_data.classify_response(response) == expected


def test_latest_position_keeps_newest_publication_per_request():
    """Stale snapshots must not be quoted as the city's current position."""
    df = pd.DataFrame(
        [
            {"tracking_code": "A1", "publication": "20210426", "response": "old position"},
            {"tracking_code": "A1", "publication": "20240630", "response": "current position"},
            {"tracking_code": "B2", "publication": "20230101", "response": "only position"},
        ]
    )
    out = nyc_data.latest_position_per_request(df)
    assert len(out) == 2
    assert out.loc[out.tracking_code == "A1", "response"].item() == "current position"


def test_latest_position_handles_empty_frame():
    assert nyc_data.latest_position_per_request(pd.DataFrame()).empty


def test_coordinates_from_record_reads_native_columns():
    assert nyc_data.coordinates_from_record(
        {"latitude": "40.6225", "longitude": "-74.0284"}
    ) == (40.6225, -74.0284)


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"latitude": None, "longitude": None},
        {"latitude": "nan", "longitude": "nan"},
        {"latitude": "0", "longitude": "0"},
    ],
)
def test_coordinates_from_record_rejects_unusable_values(record):
    assert nyc_data.coordinates_from_record(record) == (None, None)


def test_location_label_prefers_intersection():
    assert (
        nyc_data.location_label({"site_street": "4th Ave", "cross_street_1": "86th St"})
        == "4th Ave and 86th St"
    )


def test_location_label_falls_back_to_street_and_ignores_placeholders():
    assert nyc_data.location_label({"site_street": "nan", "street": "Ocean Pkwy"}) == "Ocean Pkwy"
    assert nyc_data.location_label({"site_street": "none", "street": "  "}) is None


def test_borough_name_maps_codes_and_defaults():
    assert nyc_data.borough_name("3") == "Brooklyn"
    assert nyc_data.borough_name("9") == "New York"


def test_evidence_defaults_report_availability():
    """A failed lookup must be distinguishable from a genuine zero."""
    assert nyc_data.CrashEvidence().available is True
    failed = nyc_data.CrashEvidence(available=False, error="boom")
    assert failed.injured == 0 and failed.available is False


def test_iso_cutoff_is_relative_to_today():
    assert nyc_data._iso_cutoff(0).startswith(
        nyc_data.datetime.now(nyc_data.timezone.utc).date().isoformat()
    )
