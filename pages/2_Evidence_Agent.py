"""Evidence Agent: turn a declined budget request into a data-backed campaign.

Reads the Needs Agent's handoff from `st.session_state` when present, and falls
back to a small set of known hotspots so the app is still demonstrable alone.
"""

import os
import re

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

from civic_lens.nyc_data import (
    get_311_evidence,
    get_crash_evidence,
    window_label,
)

load_dotenv()

st.set_page_config(page_title="Civic Lens - Evidence Agent", page_icon="📊", layout="wide")

TEXT_MODEL = "gemini-2.5-flash"
IMAGE_MODEL = "gemini-3-pro-image-preview"

API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_KEY")
NYC_TOKEN = os.getenv("NYC_TOKEN")

# Preloaded hotspots, used only when the Needs Agent has not handed off a record.
DEMO_HOTSPOTS = {
    "4th Ave & 86th St, Brooklyn (pedestrian safety)": {
        "latitude": 40.6225,
        "longitude": -74.0284,
        "matched_issue": "Reconstruct intersection to add a concrete pedestrian island.",
        "city_response": "Agency supports this request but capital funding is currently unavailable.",
        "borough": "Brooklyn",
    },
    "Queens Blvd & Yellowstone (bike lane)": {
        "latitude": 40.7251,
        "longitude": -73.8452,
        "matched_issue": "Install concrete jersey barriers for the protected bike lane.",
        "city_response": "Intersection is under study by the DOT.",
        "borough": "Queens",
    },
}


@st.cache_resource(show_spinner=False)
def get_client() -> genai.Client:
    """Build the Gemini client. Image generation needs the v1beta endpoint."""
    return genai.Client(api_key=API_KEY, http_options={"api_version": "v1beta"})


@st.cache_data(ttl=3600, show_spinner=False)
def crash_evidence(lat: float, lon: float, radius: int, window_days: int):
    return get_crash_evidence(
        lat, lon, radius_meters=radius, window_days=window_days, app_token=NYC_TOKEN
    )


@st.cache_data(ttl=3600, show_spinner=False)
def service_311_evidence(lat: float, lon: float, radius: int, window_days: int):
    return get_311_evidence(
        lat, lon, radius_meters=radius, window_days=window_days, app_token=NYC_TOKEN
    )


def generate_campaign_image(client: genai.Client, prompt_text: str) -> bytes | None:
    """Render an illustrative 16:9 visual for the campaign."""
    try:
        config = types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(aspect_ratio="16:9"),
        )
        result = client.models.generate_content(
            model=IMAGE_MODEL,
            contents=[
                types.Content(role="user", parts=[types.Part.from_text(text=prompt_text)])
            ],
            config=config,
        )
    except Exception as exc:  # noqa: BLE001 - surfaced so a failure is visible
        st.warning(f"Illustration unavailable ({type(exc).__name__}: {exc})")
        return None

    for candidate in result.candidates or []:
        for part in candidate.content.parts or []:
            if part.inline_data:
                return part.inline_data.data
    return None


st.title("🏙️ Civic Lens - Evidence Agent")

if not API_KEY:
    st.error(
        "Missing Gemini API key. Set `GEMINI_API_KEY` in your environment or `.env` file."
    )
    st.stop()

handoff = st.session_state.get("civic_lens_handoff")

if handoff and handoff.get("latitude") is not None:
    st.success(
        f"Using the Needs Agent's selected record: tracking code "
        f"`{handoff.get('tracking_code')}` in {handoff.get('borough')}."
    )
    issue = handoff
    issue_label = f"{handoff.get('location_string')}, {handoff.get('borough')}"
    with st.expander("Record being analyzed"):
        st.markdown(f"**Community request:** {handoff.get('matched_issue')}")
        st.markdown(f"**City response:** {handoff.get('city_response')}")
        st.caption(
            f"Register publication {handoff.get('publication')} - "
            f"coordinates {handoff.get('coordinate_source')}"
        )
else:
    st.info(
        "No record handed off yet, so this is a preloaded example. Run a search "
        "in the Needs Agent to analyze a real request."
    )
    st.page_link("pages/1_Needs_Agent.py", label="Go to the Needs Agent", icon="🔎")
    choice = st.selectbox("Or choose a known hotspot:", list(DEMO_HOTSPOTS))
    issue = DEMO_HOTSPOTS[choice]
    issue_label = choice

with st.sidebar:
    st.header("Evidence window")
    radius = st.slider("Radius (meters)", 100, 1500, 500, step=100)
    window_months = st.slider("Look back (months)", 6, 60, 24, step=6)
window_days = window_months * 30

if st.button("Generate campaign", type="primary"):
    lat, lon = float(issue["latitude"]), float(issue["longitude"])

    with st.spinner("Fetching NYPD collision and 311 records..."):
        crashes = crash_evidence(lat, lon, radius, window_days)
        calls = service_311_evidence(lat, lon, radius, window_days)

    if not crashes.available or not calls.available:
        st.error(
            "City data could not be retrieved, so no campaign was generated. "
            "Writing a campaign now would present missing data as an absence of harm."
        )
        if crashes.error:
            st.caption(f"Collision query: {crashes.error}")
        if calls.error:
            st.caption(f"311 query: {calls.error}")
        st.stop()

    period = window_label(window_days)
    st.subheader("Verified city records")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("People injured", f"{crashes.injured:,}")
    c2.metric("People killed", f"{crashes.killed:,}")
    c3.metric("Collisions", f"{crashes.crashes:,}")
    c4.metric("311 complaints", f"{calls.total_calls:,}")
    st.caption(
        f"Within {radius}m of {lat:.5f}, {lon:.5f} for {period}. "
        "Sources: NYPD Motor Vehicle Collisions (h9gi-nx95) and "
        "311 Service Requests (erm2-nwe9), counted with server-side aggregates."
    )
    if calls.top_categories:
        st.caption(
            "Leading 311 categories: "
            + ", ".join(f"{name} ({count:,})" for name, count in calls.top_categories)
        )

    payload = {
        "location": issue_label,
        "community_request": issue.get("matched_issue"),
        "city_response": issue.get("city_response"),
        "period": period,
        "radius_meters": radius,
        "people_injured": crashes.injured,
        "people_killed": crashes.killed,
        "collisions": crashes.crashes,
        "total_311_complaints": calls.total_calls,
        "top_complaint_types": calls.top_categories,
        "council_district": issue.get("council_district"),
        "tracking_code": issue.get("tracking_code"),
    }

    with st.spinner("Writing the advocacy narrative..."):
        prompt = f"""
        You are an experienced civic advocacy writer. Write a persuasive campaign
        using ONLY the figures in this verified data: {payload}

        The community requested: "{issue.get('matched_issue')}"
        The city responded: "{issue.get('city_response')}"

        Rules:
        1. Open with a title as a level-3 markdown header (###).
        2. In the first paragraph, state the community's exact request and
           respond directly to the city's stated reason for inaction.
        3. Cite every number exactly as given, and state the time period
           ({period}) and radius ({radius}m) when you first use one. Do not
           invent, round, extrapolate or add any statistic that is not above.
        4. If a count is zero, do not imply harm occurred; argue from the
           community request itself instead.
        5. Be firm and specific rather than sensational.

        Immediately after the first paragraph, include this exact tag on its own line:
        [IMAGE: A photorealistic street view of an NYC street reflecting the issue
        in the community request, highly detailed, dramatic lighting]
        """
        try:
            raw_story = get_client().models.generate_content(
                model=TEXT_MODEL, contents=prompt
            ).text
        except Exception as exc:  # noqa: BLE001
            st.error(f"Narrative generation failed ({type(exc).__name__}: {exc})")
            st.stop()

    st.divider()
    for part in re.split(r"(\[IMAGE:.*?\])", raw_story, flags=re.DOTALL):
        part = part.strip()
        if not part:
            continue
        if part.startswith("[IMAGE:"):
            image_prompt = part[len("[IMAGE:") :].rstrip("]").strip()
            with st.spinner("Rendering illustration..."):
                image_bytes = generate_campaign_image(get_client(), image_prompt)
            if image_bytes:
                st.image(
                    image_bytes,
                    caption=(
                        "AI-generated illustration. This is not a photograph of "
                        "this location and is not evidence."
                    ),
                    use_container_width=True,
                )
        else:
            st.markdown(part)

    st.divider()
    with st.expander("View the data given to the model"):
        st.json(payload)
    st.caption(
        "Verify every figure against the linked NYC Open Data sources before "
        "sending this to an elected official."
    )
