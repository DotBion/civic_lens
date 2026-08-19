"""Socrata access layer shared by the Needs Agent and the Evidence Agent.

All evidence counts are computed with SoQL aggregates rather than by downloading
rows and counting them locally. Row-based counting silently caps at the query
LIMIT: a 500m circle around 4th Ave & 86th St has 17,283 311 records since 2024,
so a `LIMIT 5000` fetch reported 5,000 and understated the real figure by 71%.
Numbers reported to a user as evidence must not depend on a fetch limit.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

import pandas as pd
from sodapy import Socrata

SOCRATA_DOMAIN = "data.cityofnewyork.us"

# Register of Community Board Budget Requests
BUDGET_REQUESTS_DATASET = "vn4m-mk4t"
# Motor Vehicle Collisions - Crashes
CRASHES_DATASET = "h9gi-nx95"
# 311 Service Requests from 2010 to Present
SERVICE_311_DATASET = "erm2-nwe9"

# This register numbers boroughs ALPHABETICALLY, not with the standard NYC
# borough codes (where 1 is Manhattan and 2 is the Bronx). Verified three ways
# against the full 95,389-row dataset:
#
#   * Of the rows whose own address text names a borough, the split is total:
#     all 841 saying "Bronx" are boro=1, all 1,684 saying "Brooklyn" are boro=2,
#     and all 30 saying "Staten Island" are boro=5.
#   * Community board numbers match: boro=2 runs to board 18 and only Brooklyn
#     has 18 boards; boro=4 runs to 14 (Queens); boro=5 runs to 3 (Staten
#     Island); boro=1 and boro=3 run to 12, as Bronx and Manhattan both do.
#   * Sample addresses agree, e.g. boro=1 holds "519 St Anns Avenue, Bronx".
#
# Using the standard codes here silently returns the wrong borough for three of
# the five: a Brooklyn search answers with Manhattan records, Manhattan with
# Bronx, and Bronx with Brooklyn.
BOROUGH_CODES = {
    "Bronx": "1",
    "Brooklyn": "2",
    "Manhattan": "3",
    "Queens": "4",
    "Staten Island": "5",
}
BOROUGH_NAMES = {code: name for name, code in BOROUGH_CODES.items()}

# The register's derived geo columns (latitude, longitude, nta, postcode,
# council_disctrict) were themselves produced under the standard-code
# assumption, so for boroughs 1-3 they can point at the wrong borough entirely:
# a row reading "PS 138, Bronx, NY" (boro=1) carries nta MN1102 and zip 10035,
# both in Manhattan. The NTA prefix says which borough the stored coordinates
# actually fall in, so it is used to screen them.
NTA_PREFIXES = {
    "Bronx": "BX",
    "Brooklyn": "BK",
    "Manhattan": "MN",
    "Queens": "QN",
    "Staten Island": "SI",
}

# The `response` column is free text written by OMB. Grouping it by outcome
# matters because the three categories are not interchangeable: "further study
# is needed" is a deferral, not a funding denial, and presenting it as one
# overstates the case being made to a council member.
#
# The original filter looked for 'Unable to prioritize', 'Further study' and
# 'not funded'. Measured against the full dataset that filter matched 12,144
# rows while missing 14,199 rows that are explicit funding refusals, and its
# 'not funded' clause matched only 37 rows. 'Further study' alone accounted for
# 10,861 of the 12,144 matches, so the filter was mostly returning deferrals.
DENIAL_PATTERNS: dict[str, tuple[str, ...]] = {
    "not_funded": (
        "Unable to prioritize",
        "not funded",
        "funds are insufficient",
        "fiscal constraints",
        "availability of funds is uncertain",
        "does not have the funding",
        "no funding is available",
    ),
    "deferred": (
        "Further study",
        "requires additional information",
        "under review",
    ),
    "deflected": (
        "attention of your Elected Officials",
        "please contact the agency",
        "does not take any position",
    ),
}

ALL_DENIAL_CATEGORIES = tuple(DENIAL_PATTERNS)


def escape_soql_literal(value: object) -> str:
    """Escape a value for use inside a single-quoted SoQL string literal.

    Keyword and borough values reach the query builders from Gemini's intent
    extraction, which is untrusted input as far as query construction goes.
    """
    return str(value).replace("'", "''")


def _client(app_token: str | None = None, timeout: int = 60) -> Socrata:
    """Build a Socrata client, preferring an app token to avoid throttling."""
    token = app_token or os.getenv("NYC_TOKEN") or os.getenv("SOCRATA_APP_TOKEN")
    return Socrata(SOCRATA_DOMAIN, token or None, timeout=timeout)


def _iso_cutoff(days: int) -> str:
    """Return a floating-timestamp cutoff `days` before today.

    The cutoff is relative so the evidence window does not silently age into a
    multi-year total, which is what a hardcoded '2024-01-01' start does.
    """
    cutoff = datetime.now(timezone.utc).date() - timedelta(days=days)
    return f"{cutoff.isoformat()}T00:00:00.000"


def build_denial_clause(categories: tuple[str, ...] = ALL_DENIAL_CATEGORIES) -> str:
    """Build the SoQL predicate matching city responses that withhold funding."""
    patterns: list[str] = []
    for category in categories:
        if category not in DENIAL_PATTERNS:
            raise ValueError(
                f"Unknown denial category {category!r}; "
                f"expected one of {ALL_DENIAL_CATEGORIES}"
            )
        patterns.extend(DENIAL_PATTERNS[category])

    clauses = [f"response LIKE '%{escape_soql_literal(p)}%'" for p in patterns]
    return "(" + " OR ".join(clauses) + ")"


def classify_response(response: object) -> str:
    """Label a city response with the outcome category it expresses."""
    text = str(response or "").lower()
    for category in ("not_funded", "deferred", "deflected"):
        if any(p.lower() in text for p in DENIAL_PATTERNS[category]):
            return category
    return "other"


def build_requests_query(
    keyword: str,
    borough: str | None = None,
    categories: tuple[str, ...] = ALL_DENIAL_CATEGORIES,
    require_location: bool = True,
    limit: int = 2000,
) -> dict[str, object]:
    """Build the keyword/borough filtered query for the budget request register."""
    where = [build_denial_clause(categories)]

    if require_location:
        where.append(
            "(street IS NOT NULL OR site_street IS NOT NULL "
            "OR cross_street_1 IS NOT NULL OR latitude IS NOT NULL)"
        )

    if borough and borough in BOROUGH_CODES:
        where.append(f"boro = '{escape_soql_literal(BOROUGH_CODES[borough])}'")

    params: dict[str, object] = {
        "where": " AND ".join(where),
        # Newest publication first so deduplication keeps the city's current
        # position on each request.
        "order": "publication DESC",
        "limit": limit,
    }
    if keyword:
        params["q"] = keyword
    return params


def latest_position_per_request(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the newest publication for each tracking_code.

    The register is published as a snapshot each budget cycle, so it holds
    95,389 rows for 32,599 distinct tracking codes. The same request carries
    different responses in different snapshots (tracking code 410202230C reads
    "Further study ... is needed" in the 2024 snapshot but "The agency requires
    additional information" in 2021). Without this collapse the agent can quote
    a years-old response as the city's current excuse.
    """
    if df.empty or "tracking_code" not in df.columns:
        return df

    out = df
    if "publication" in out.columns:
        out = out.sort_values("publication", ascending=False)
    return out.drop_duplicates(subset="tracking_code", keep="first").reset_index(drop=True)


def fetch_unfunded_requests(
    keyword: str,
    borough: str | None = None,
    categories: tuple[str, ...] = ALL_DENIAL_CATEGORIES,
    limit: int = 2000,
    app_token: str | None = None,
) -> pd.DataFrame:
    """Fetch community board requests the city has declined to fund."""
    params = build_requests_query(
        keyword, borough=borough, categories=categories, limit=limit
    )
    client = _client(app_token)
    try:
        records = client.get(BUDGET_REQUESTS_DATASET, **params)
    finally:
        client.close()

    df = pd.DataFrame.from_records(records)
    df = latest_position_per_request(df)
    if not df.empty:
        df["outcome"] = df["response"].map(classify_response) if "response" in df else "other"
    return df


def coordinates_agree_with_borough(record: object) -> bool:
    """Check a record's stored coordinates against the borough it belongs to.

    Returns True when there is no NTA to judge by, so a missing label never
    discards otherwise usable coordinates.
    """
    if record is None:
        return True

    get = record.get if hasattr(record, "get") else lambda k, d=None: None
    nta = str(get("nta") or "").strip().upper()
    if len(nta) < 2:
        return True

    expected = NTA_PREFIXES.get(borough_name(get("boro")))
    if expected is None:
        return True
    return nta.startswith(expected)


def coordinates_from_record(record: object) -> tuple[float | None, float | None]:
    """Read the register's own latitude/longitude for a record, if usable.

    Only 2,447 of 95,389 rows carry coordinates, so callers still need a
    geocoding fallback. Coordinates that fall in a different borough than the
    record's own are discarded, because a pin in the wrong borough is worse for
    a hyper-local campaign than no pin at all.
    """
    if record is None:
        return None, None

    get = record.get if hasattr(record, "get") else lambda k, d=None: None
    try:
        lat = float(get("latitude"))
        lon = float(get("longitude"))
    except (TypeError, ValueError):
        return None, None

    if pd.isna(lat) or pd.isna(lon) or (lat == 0 and lon == 0):
        return None, None
    if not coordinates_agree_with_borough(record):
        return None, None
    return lat, lon


def location_label(record: object) -> str | None:
    """Build a human-readable location string from the register's fields."""
    if record is None:
        return None

    get = record.get if hasattr(record, "get") else lambda k, d=None: None

    def clean(value: object) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        if text.lower() in {"", "nan", "none", "n/a"}:
            return None
        return text

    site = clean(get("site_street"))
    cross = clean(get("cross_street_1"))
    if site and cross:
        return f"{site} and {cross}"
    return site or cross or clean(get("street"))


def borough_name(record_boro: object) -> str:
    """Map the register's numeric borough code to a borough name."""
    return BOROUGH_NAMES.get(str(record_boro).strip(), "New York")


@dataclass
class CrashEvidence:
    """Injury and fatality totals near a point.

    `available` distinguishes "the city recorded no crashes here" from "the
    query failed", because reporting a failure as zero injuries argues against
    the very campaign the tool is trying to support.
    """

    injured: int = 0
    killed: int = 0
    crashes: int = 0
    window_days: int = 0
    radius_meters: int = 0
    available: bool = True
    error: str | None = None


@dataclass
class Service311Evidence:
    """311 complaint volume near a point, with the leading categories."""

    total_calls: int = 0
    top_category: str | None = None
    top_categories: list[tuple[str, int]] = field(default_factory=list)
    window_days: int = 0
    radius_meters: int = 0
    available: bool = True
    error: str | None = None


def get_crash_evidence(
    lat: float,
    lon: float,
    radius_meters: int = 500,
    window_days: int = 365 * 2,
    app_token: str | None = None,
) -> CrashEvidence:
    """Total injuries, deaths and crashes near a point, via SoQL aggregates."""
    cutoff = _iso_cutoff(window_days)
    query = (
        "SELECT sum(number_of_persons_injured) AS injured, "
        "sum(number_of_persons_killed) AS killed, count(*) AS crashes "
        f"WHERE within_circle(location, {float(lat)}, {float(lon)}, {int(radius_meters)}) "
        f"AND crash_date > '{cutoff}'"
    )

    client = _client(app_token)
    try:
        rows = client.get(CRASHES_DATASET, query=query)
    except Exception as exc:  # noqa: BLE001 - surfaced to the UI, not swallowed
        return CrashEvidence(
            window_days=window_days,
            radius_meters=radius_meters,
            available=False,
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        client.close()

    row = rows[0] if rows else {}
    return CrashEvidence(
        injured=int(float(row.get("injured") or 0)),
        killed=int(float(row.get("killed") or 0)),
        crashes=int(float(row.get("crashes") or 0)),
        window_days=window_days,
        radius_meters=radius_meters,
    )


def get_311_evidence(
    lat: float,
    lon: float,
    radius_meters: int = 500,
    window_days: int = 365 * 2,
    top_n: int = 5,
    app_token: str | None = None,
) -> Service311Evidence:
    """Total 311 volume and leading complaint types near a point."""
    cutoff = _iso_cutoff(window_days)
    circle = (
        f"within_circle(location, {float(lat)}, {float(lon)}, {int(radius_meters)}) "
        f"AND created_date > '{cutoff}'"
    )

    client = _client(app_token)
    try:
        total_rows = client.get(
            SERVICE_311_DATASET, query=f"SELECT count(*) AS n WHERE {circle}"
        )
        category_rows = client.get(
            SERVICE_311_DATASET,
            query=(
                f"SELECT complaint_type, count(*) AS n WHERE {circle} "
                f"GROUP BY complaint_type ORDER BY n DESC LIMIT {int(top_n)}"
            ),
        )
    except Exception as exc:  # noqa: BLE001 - surfaced to the UI, not swallowed
        return Service311Evidence(
            window_days=window_days,
            radius_meters=radius_meters,
            available=False,
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        client.close()

    total = int(float(total_rows[0].get("n") or 0)) if total_rows else 0
    categories = [
        (str(r.get("complaint_type")), int(float(r.get("n") or 0)))
        for r in (category_rows or [])
    ]
    return Service311Evidence(
        total_calls=total,
        top_category=categories[0][0] if categories else None,
        top_categories=categories,
        window_days=window_days,
        radius_meters=radius_meters,
    )


def window_label(window_days: int) -> str:
    """Describe an evidence window as a date range, for citation in output."""
    start: date = datetime.now(timezone.utc).date() - timedelta(days=window_days)
    return f"{start.isoformat()} to {datetime.now(timezone.utc).date().isoformat()}"
