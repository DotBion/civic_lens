"""Civic Lens entry point.

Both agents run as pages of a single Streamlit app so that a record found by the
Needs Agent can be handed to the Evidence Agent through `st.session_state`.
Session state is per browser session, so launching the two pages as separate
`streamlit run` processes would leave them unable to exchange anything.

Run with: streamlit run app.py
"""

import streamlit as st

st.set_page_config(page_title="Civic Lens", page_icon="🗽", layout="wide")

st.title("🗽 Civic Lens")
st.markdown(
    "**An agentic civic advocacy engine, grounded in NYC Open Data.** "
    "Find local budget requests the city has declined, then build a "
    "data-backed case for them."
)

handoff = st.session_state.get("civic_lens_handoff")

left, right = st.columns(2)

with left:
    with st.container(border=True):
        st.subheader("1. Needs Agent")
        st.write(
            "Turns a plain-language neighborhood concern into a ranked list of "
            "community board budget requests the city declined, deferred, or "
            "deflected."
        )
        st.page_link("pages/1_Needs_Agent.py", label="Open the Needs Agent", icon="🔎")

with right:
    with st.container(border=True):
        st.subheader("2. Evidence Agent")
        st.write(
            "Counts nearby collisions, injuries, and 311 complaints for a chosen "
            "request, then drafts an advocacy campaign that cites only those figures."
        )
        st.page_link("pages/2_Evidence_Agent.py", label="Open the Evidence Agent", icon="📊")

if handoff:
    st.success(
        f"A record is currently handed off: tracking code "
        f"`{handoff.get('tracking_code')}` in {handoff.get('borough')}."
    )
else:
    st.info("Start with the Needs Agent, then pass its top match to the Evidence Agent.")

st.divider()
st.subheader("How to read the output")
st.markdown(
    """
- **Counts are exact.** Collision and 311 totals come from server-side
  aggregates over a chosen radius and time window, not from a capped sample.
- **A failed lookup is never shown as zero.** If city data cannot be
  retrieved, the campaign is not generated, because "no data" and "no harm"
  are not the same claim.
- **"Deferred" is not "denied."** A response asking for further study is a
  deferral; the Needs Agent labels these separately because they make a
  weaker case than an explicit funding refusal.
- **Only the newest response is shown.** The register republishes every
  request each budget cycle, so only the most recent response for each
  tracking code is used.
- **Generated images are illustrations,** not photographs of the location,
  and are not evidence.
"""
)

st.subheader("Data sources")
st.markdown(
    """
| Dataset | ID | Used for |
| --- | --- | --- |
| Register of Community Board Budget Requests | `vn4m-mk4t` | Requests and city responses |
| Motor Vehicle Collisions – Crashes | `h9gi-nx95` | Injuries, deaths, collisions |
| 311 Service Requests | `erm2-nwe9` | Complaint volume and categories |
"""
)
st.caption(
    "Verify every figure against the source datasets before sending anything "
    "to an elected official."
)
