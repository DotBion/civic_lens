"""Address geocoding fallback for records the register has no coordinates for.

Only 2,447 of the register's 95,389 rows carry coordinates, so most records must
be located from their free-text street fields. Those fields are entered by
community boards and are unreliable: a Brooklyn (boro=3) record can carry the
text "West Houston Street and West Street", which geocodes to Manhattan. Every
geocoded result is therefore checked against the borough the register assigns to
the record, and rejected on mismatch rather than dropping a misplaced pin.
"""

from __future__ import annotations

import threading
import time

from geopy.exc import GeocoderServiceError, GeocoderTimedOut
from geopy.geocoders import Nominatim

NOMINATIM_USER_AGENT = "civic-lens-advocacy-engine (https://github.com/civic-lens)"

# Nominatim's usage policy allows at most one request per second from a client.
_MIN_INTERVAL_SECONDS = 1.0
_rate_limit_lock = threading.Lock()
_last_request_at = 0.0

# Each NYC borough is a county, which is what Nominatim reports in its
# structured address. This is the check that catches a cross-borough result.
BOROUGH_COUNTIES = {
    "Manhattan": ("new york county", "manhattan"),
    "Bronx": ("bronx county", "the bronx", "bronx"),
    "Brooklyn": ("kings county", "brooklyn"),
    "Queens": ("queens county", "queens"),
    "Staten Island": ("richmond county", "staten island"),
}


def _throttle() -> None:
    global _last_request_at
    with _rate_limit_lock:
        elapsed = time.monotonic() - _last_request_at
        if elapsed < _MIN_INTERVAL_SECONDS:
            time.sleep(_MIN_INTERVAL_SECONDS - elapsed)
        _last_request_at = time.monotonic()


def result_matches_borough(raw_address: dict | None, borough: str | None) -> bool:
    """Check a Nominatim structured address against an expected borough.

    Returns True when there is nothing to contradict: an unknown borough, or a
    response without the fields needed to judge.
    """
    if not borough or borough not in BOROUGH_COUNTIES:
        return True
    if not raw_address:
        return True

    accepted = BOROUGH_COUNTIES[borough]
    # Nominatim places the borough in different fields depending on the match.
    candidates = [
        str(raw_address.get(field, "")).lower()
        for field in ("county", "city_district", "suburb", "borough", "city", "town")
    ]
    observed = [value for value in candidates if value]
    if not observed:
        return True

    if any(any(name in value for name in accepted) for value in observed):
        return True

    # Only reject when the response clearly names a different borough.
    other_names = [
        name
        for other, names in BOROUGH_COUNTIES.items()
        if other != borough
        for name in names
    ]
    return not any(any(name in value for name in other_names) for value in observed)


def geocode_address(
    address: str | None,
    borough: str | None = None,
    timeout: int = 10,
) -> tuple[float | None, float | None]:
    """Resolve a street address or intersection to coordinates.

    Returns (None, None) when the address cannot be resolved, or when the result
    falls outside the borough the register assigned to the record.
    """
    if not address or str(address).strip().lower() in {"", "nan", "none", "n/a"}:
        return None, None

    parts = [str(address).strip()]
    if borough and borough != "New York":
        parts.append(borough)
    parts.append("New York, NY")

    _throttle()
    geolocator = Nominatim(user_agent=NOMINATIM_USER_AGENT)
    try:
        location = geolocator.geocode(
            ", ".join(parts), timeout=timeout, addressdetails=True
        )
    except (GeocoderTimedOut, GeocoderServiceError):
        return None, None

    if location is None:
        return None, None

    raw_address = (location.raw or {}).get("address") if hasattr(location, "raw") else None
    if not result_matches_borough(raw_address, borough):
        return None, None

    return location.latitude, location.longitude
