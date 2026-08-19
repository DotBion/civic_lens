"""Offline tests for geocoding guards."""

import pytest

from civic_lens import geocode


def test_blank_addresses_short_circuit(monkeypatch):
    """Placeholder values must not reach the geocoder at all."""
    def fail(*args, **kwargs):  # pragma: no cover
        raise AssertionError("geocoder should not be called")

    monkeypatch.setattr(geocode.Nominatim, "geocode", fail, raising=False)
    for value in (None, "", "   ", "nan", "None", "N/A"):
        assert geocode.geocode_address(value, "Brooklyn") == (None, None)


def test_borough_mismatch_is_rejected():
    """A Manhattan result for a Brooklyn record is a mislocated pin, not a hit."""
    manhattan = {"county": "New York County", "city": "City of New York"}
    assert geocode.result_matches_borough(manhattan, "Brooklyn") is False
    assert geocode.result_matches_borough(manhattan, "Manhattan") is True


def test_borough_match_accepted_from_alternate_fields():
    assert geocode.result_matches_borough({"city_district": "Brooklyn"}, "Brooklyn") is True
    assert geocode.result_matches_borough({"county": "Kings County"}, "Brooklyn") is True
    assert geocode.result_matches_borough({"suburb": "Staten Island"}, "Staten Island") is True


@pytest.mark.parametrize("address", [None, {}, {"road": "Main St"}])
def test_ambiguous_results_are_not_rejected(address):
    """Absence of evidence must not discard an otherwise usable result."""
    assert geocode.result_matches_borough(address, "Brooklyn") is True


def test_unknown_borough_disables_the_check():
    assert geocode.result_matches_borough({"county": "Kings County"}, None) is True
    assert geocode.result_matches_borough({"county": "Kings County"}, "New York") is True


def test_geocode_rejects_cross_borough_result(monkeypatch):
    class FakeLocation:
        latitude, longitude = 40.7284, -74.0092
        raw = {"address": {"county": "New York County"}}

    monkeypatch.setattr(
        geocode.Nominatim, "geocode", lambda self, *a, **k: FakeLocation(), raising=False
    )
    monkeypatch.setattr(geocode, "_throttle", lambda: None)

    assert geocode.geocode_address("West Houston Street and West Street", "Brooklyn") == (
        None,
        None,
    )
    assert geocode.geocode_address("West Houston Street and West Street", "Manhattan") == (
        40.7284,
        -74.0092,
    )
