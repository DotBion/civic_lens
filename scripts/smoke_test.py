"""Live smoke test against NYC Open Data. Requires network; no API keys needed.

Run: python scripts/smoke_test.py
"""

from __future__ import annotations

import sys

import pandas as pd

from civic_lens.nyc_data import (
    coordinates_from_record,
    fetch_unfunded_requests,
    get_311_evidence,
    get_crash_evidence,
    location_label,
    window_label,
)

# 4th Ave & 86th St, Brooklyn
LAT, LON = 40.6225, -74.0284


def main() -> int:
    failures: list[str] = []

    print(f"Evidence window: {window_label(730)}\n")

    crashes = get_crash_evidence(LAT, LON)
    print(f"crashes  available={crashes.available} injured={crashes.injured} "
          f"killed={crashes.killed} collisions={crashes.crashes}")
    if not crashes.available:
        failures.append(f"crash query failed: {crashes.error}")

    calls = get_311_evidence(LAT, LON)
    print(f"311      available={calls.available} total={calls.total_calls:,} "
          f"top={calls.top_category}")
    for name, count in calls.top_categories:
        print(f"           {count:>7,}  {name}")
    if not calls.available:
        failures.append(f"311 query failed: {calls.error}")
    # The old row-counting implementation capped at its LIMIT of 5000.
    if calls.total_calls == 5000:
        failures.append("311 total is exactly 5000, which suggests truncation")

    # The register numbers boroughs alphabetically, so a Brooklyn search must
    # return boro=2. Checking the borough code that comes back guards against
    # silently reverting to the standard NYC codes, which return Manhattan here.
    df = fetch_unfunded_requests("traffic safety", borough="Brooklyn", limit=1000)
    print(f"\nrequests rows={len(df)}")
    if df.empty:
        failures.append("no budget requests returned")
    else:
        codes = set(df.get("boro", pd.Series(dtype=str)).astype(str))
        print(f"         borough codes returned={codes} (expected {{'2'}} for Brooklyn)")
        if codes != {"2"}:
            failures.append(f"Brooklyn search returned borough codes {codes}, expected {{'2'}}")
        if "tracking_code" in df:
            duplicates = len(df) - df.tracking_code.nunique()
            print(f"         duplicate tracking codes after dedupe={duplicates}")
            if duplicates:
                failures.append(f"{duplicates} duplicate tracking codes survived dedupe")
        print(f"         outcomes={df.outcome.value_counts().to_dict()}")
        with_coords = sum(
            coordinates_from_record(r)[0] is not None for _, r in df.iterrows()
        )
        print(f"         native coordinates={with_coords}/{len(df)}")
        row = df.iloc[0]
        print(f"         sample={location_label(row)!r} pub={row.get('publication')}")

    print()
    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        return 1
    print("All live checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
