"""Needs Agent: find community board budget requests the city declined to fund.

Ranked results are written to `st.session_state["civic_lens_handoff"]` so the
Evidence Agent page can build a campaign from a real search instead of a
hardcoded list of demo intersections.
"""

import json
import os

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from thefuzz import fuzz

from civic_lens import geocode
from civic_lens.nyc_data import (
    ALL_DENIAL_CATEGORIES,
    BOROUGH_CODES,
    borough_name,
    coordinates_from_record,
    fetch_unfunded_requests,
    location_label,
)

st.set_page_config(page_title="Civic Lens - Needs Agent", page_icon="🔎", layout="wide")

OUTCOME_LABELS = {
    "not_funded": "Not funded",
    "deferred": "Deferred / under study",
    "deflected": "Referred elsewhere",
    "other": "Other",
}


def get_secret(name: str) -> str | None:
    """Read a config value from Streamlit secrets, falling back to the environment.

    `st.secrets` raises when no secrets file exists, which is the normal case for
    a local run configured through environment variables.
    """
    try:
        value = st.secrets.get(name)
    except Exception:  # noqa: BLE001 - absent secrets file is not an error here
        value = None
    return value or os.getenv(name)


GEMINI_KEY = get_secret("GEMINI_KEY") or get_secret("GEMINI_API_KEY")
NYC_TOKEN = get_secret("NYC_TOKEN")

if not GEMINI_KEY:
    st.error(
        "Missing Gemini API key. Set `GEMINI_KEY` in the environment "
        "(or `.streamlit/secrets.toml`) and reload."
    )
    st.stop()

INTENT_MODEL = "gemini-2.5-flash"

# Constraining the response to this schema removes the need to strip markdown
# fences off the reply, and the enum keeps the borough to a value the register
# actually uses.
INTENT_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "keyword": types.Schema(type=types.Type.STRING),
        "borough": types.Schema(
            type=types.Type.STRING, enum=[*BOROUGH_CODES, "Unknown"]
        ),
    },
    required=["keyword", "borough"],
)


@st.cache_resource(show_spinner=False)
def get_client() -> genai.Client:
    return genai.Client(api_key=GEMINI_KEY)


if not NYC_TOKEN:
    st.sidebar.warning(
        "No `NYC_TOKEN` set. NYC Open Data throttles untokenized requests, "
        "so searches may be slow or fail under load."
    )


@st.cache_data(ttl=3600, show_spinner=False)
def get_search_intent(user_query: str) -> dict:
    """Extract a database keyword and target borough from a natural language query."""
    prompt = f"""
    Analyze this resident's query: '{user_query}'

    1. "keyword": a single broad search term for a municipal budget database
       (for example 'safety', 'lighting', 'parks', 'traffic', 'flooding').
    2. "borough": the NYC borough the resident is asking about, or "Unknown"
       if the query does not identify one.
    """
    fallback = {"keyword": "safety", "borough": ""}
    try:
        response = get_client().models.generate_content(
            model=INTENT_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=INTENT_SCHEMA,
                temperature=0,
            ),
        )
        parsed = json.loads(response.text)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        st.warning(f"Could not parse intent ({type(exc).__name__}); using a broad search.")
        return fallback
    except Exception as exc:  # noqa: BLE001 - API/network failure
        st.warning(
            f"Intent extraction unavailable ({type(exc).__name__}); using a broad search."
        )
        return fallback

    keyword = str(parsed.get("keyword") or fallback["keyword"]).strip()
    borough = str(parsed.get("borough") or "").strip()
    # Defensive: the schema constrains this, but a wrong borough silently
    # searches the wrong half of the city, so it is verified here too.
    if borough not in BOROUGH_CODES:
        borough = ""
    return {"keyword": keyword, "borough": borough}


@st.cache_data(ttl=3600, show_spinner=False)
def load_requests(keyword: str, borough: str, categories: tuple[str, ...]) -> pd.DataFrame:
    return fetch_unfunded_requests(
        keyword, borough=borough or None, categories=categories, app_token=NYC_TOKEN
    )


@st.cache_data(ttl=86400, show_spinner=False)
def resolve_coordinates(address: str | None, boro: str) -> tuple[float | None, float | None]:
    return geocode.geocode_address(address, boro)


def rank_requests(df: pd.DataFrame, user_query: str) -> pd.DataFrame:
    """Score records by text similarity to the query, preferring locatable ones."""

    def searchable_text(row: pd.Series) -> str:
        fields = ("request", "explanation", "street", "site_street", "cross_street_1")
        return " ".join(str(row.get(f) or "") for f in fields).lower()

    def is_locatable(row: pd.Series) -> bool:
        lat, lon = coordinates_from_record(row)
        return lat is not None or location_label(row) is not None

    scored = df.copy()
    scored["match_score"] = scored.apply(
        lambda row: fuzz.token_set_ratio(user_query.lower(), searchable_text(row)), axis=1
    )
    scored["locatable"] = scored.apply(is_locatable, axis=1)
    # A "not funded" response is a stronger campaign target than a deferral.
    priority = {"not_funded": 0, "deflected": 1, "deferred": 2, "other": 3}
    scored["outcome_rank"] = scored.get("outcome", pd.Series("other", index=scored.index)).map(
        lambda value: priority.get(value, 3)
    )
    return scored.sort_values(
        by=["locatable", "outcome_rank", "match_score"], ascending=[False, True, False]
    ).reset_index(drop=True)


st.title("🗽 Civic Lens - Needs Agent")
st.markdown(
    "Search the **Register of Community Board Budget Requests** for local asks "
    "the city has declined, deferred, or deflected."
)

with st.sidebar:
    st.header("Search")
    user_query = st.text_area(
        "What is the issue?",
        placeholder="e.g. 'I live in Bay Ridge, what are the traffic safety issues?'",
        height=140,
    )
    selected_categories = st.multiselect(
        "City response types",
        options=list(ALL_DENIAL_CATEGORIES),
        default=["not_funded", "deferred"],
        format_func=lambda key: OUTCOME_LABELS[key],
        help=(
            "'Not funded' is an explicit refusal. 'Deferred' means the agency asked "
            "for more study, which is a weaker basis for a campaign."
        ),
    )
    search_clicked = st.button("Run agent analysis", type="primary")
    st.divider()
    st.caption(
        "Each budget cycle republishes the whole register, so only the most recent "
        "response for each tracking code is shown."
    )

def run_search(query: str, categories: list[str]) -> None:
    """Search the register and store the ranked results for later reruns."""
    if not categories:
        st.warning("Select at least one city response type.")
        return

    with st.spinner("Analyzing intent and querying NYC Open Data..."):
        intent = get_search_intent(query)
        df = load_requests(intent["keyword"], intent["borough"], tuple(categories))

    if df.empty:
        st.warning("No matching records. Try a broader keyword or more response types.")
        return

    # Selecting a record reruns the script, at which point the button is no
    # longer pressed, so results are kept in session state instead of being
    # recomputed (or lost) on every interaction.
    st.session_state["needs_results"] = {
        "query": query,
        "intent": intent,
        "ranked": rank_requests(df, query),
    }


def render_results(results: dict) -> None:
    """Render the ranked matches and publish the selected record as the handoff."""
    ranked = results["ranked"]
    intent = results["intent"]

    st.info(
        f"**Intent extracted:** searching for `{intent['keyword']}` "
        f"in `{intent['borough'] or 'all boroughs'}`"
    )
    st.caption(
        f"{len(ranked):,} distinct requests matched, deduplicated from the register's "
        "per-cycle snapshots and ranked by response type, then wording overlap."
    )

    def option_label(index: int) -> str:
        row = ranked.iloc[index]
        request = str(row.get("request") or "Untitled request")
        trimmed = request if len(request) <= 90 else request[:87] + "..."
        return f"[{OUTCOME_LABELS.get(row.get('outcome'), 'Other')}] {trimmed}"

    choice = st.selectbox(
        "Select the request to build a campaign around:",
        options=range(min(len(ranked), 50)),
        format_func=option_label,
        help="Ordered best-first, but the ranking is heuristic. Read a few before choosing.",
    )

    record = ranked.iloc[choice]
    boro_name = borough_name(record.get("boro"))
    label = location_label(record)

    lat, lon = coordinates_from_record(record)
    coordinate_source = "NYC Open Data"
    if lat is None:
        with st.spinner("Geocoding the record's address..."):
            lat, lon = resolve_coordinates(label, boro_name)
        coordinate_source = "geocoded from address" if lat is not None else "unavailable"

    left, right = st.columns(2)

    with left:
        st.metric(
            "Wording overlap with your query",
            f"{int(record['match_score'])}%",
            help=(
                "Fuzzy string overlap between your wording and the record text. "
                "It measures wording similarity, not how strong the case is."
            ),
        )
        st.markdown(f"**Outcome:** {OUTCOME_LABELS.get(record.get('outcome'), 'Other')}")
        st.markdown(f"**Agency:** {record.get('responsible_agency') or 'Not stated'}")
        st.markdown(f"**Borough:** {boro_name} (Board {record.get('board')})")
        if record.get("council_disctrict"):
            st.markdown(f"**Council district:** {record.get('council_disctrict')}")
        st.markdown(f"**Location:** {label or 'Not specified'}")
        st.markdown(f"**Register publication:** {record.get('publication') or 'Unknown'}")

        with st.container(border=True):
            st.write("**Community request**")
            st.write(record.get("request"))
            st.divider()
            st.write("**City response**")
            st.write(record.get("response"))

    with right:
        if lat is not None and lon is not None:
            st.write(f"**Location** ({coordinate_source})")
            st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}), zoom=14)
            if coordinate_source.startswith("geocoded"):
                st.caption(
                    "Geocoded from a free-text address, so this pin is approximate. "
                    "Results outside the record's borough are discarded."
                )
        else:
            st.warning(
                "This record has no coordinates in NYC Open Data and its address "
                "could not be resolved within the correct borough."
            )

    handoff = {
        "query_intent": results["query"],
        "matched_issue": record.get("request"),
        "city_response": record.get("response"),
        "outcome": record.get("outcome"),
        "agency": record.get("responsible_agency"),
        "location_string": label,
        "borough": boro_name,
        "council_district": record.get("council_disctrict"),
        "latitude": lat,
        "longitude": lon,
        "coordinate_source": coordinate_source,
        "tracking_code": record.get("tracking_code"),
        "publication": record.get("publication"),
    }
    st.session_state["civic_lens_handoff"] = handoff

    st.divider()
    if lat is not None:
        st.success("Handoff ready.")
        st.page_link(
            "pages/2_Evidence_Agent.py",
            label="Build the campaign in the Evidence Agent",
            icon="\U0001F4CA",
        )
    else:
        st.info(
            "The Evidence Agent needs coordinates to count nearby collisions and "
            "311 calls, so this record cannot be analyzed. Pick another match."
        )

    st.subheader("All matches")
    display_columns = [
        c
        for c in ("publication", "request", "responsible_agency", "outcome", "match_score")
        if c in ranked.columns
    ]
    st.dataframe(ranked[display_columns].head(50), use_container_width=True, hide_index=True)

    with st.expander("View handoff payload"):
        st.json(handoff)


if search_clicked and user_query:
    run_search(user_query, selected_categories)

stored_results = st.session_state.get("needs_results")
if stored_results:
    render_results(stored_results)
else:
    st.info("Enter a neighborhood concern in the sidebar to search the register.")
