# Civic Lens

**An Agentic AI Civic Advocacy Engine — for the people, by the people.**

---

## About the Project
Developed an Agentic AI-powered civic tech platform utilizing a multi-agent architecture to transform natural language citizen complaints into actionable political advocacy campaigns. Built entirely on Google Cloud using the Gemini GenAI SDK, the system employs a "Needs Agent" to autonomously query NYC Open Data, extract geospatial intent, and rank dormant municipal requests. A secondary "Evidence Agent" then cross-references this data with live 311 calls and crash stats, generating hyper-local, data-backed advocacy emails and visual dashboards that bridge the gap between grassroots needs and City Council funding.

- Engineered a dual-agent LLM architecture ("Needs" & "Evidence" Agents) using Gemini 2.5 and Python to autonomously process natural language complaints into actionable municipal budget priorities.

- Built a dynamic data pipeline integrating the Socrata API to ground AI outputs in NYC Open Data, generating hallucination-free, multimodal advocacy kits containing tailored text, localized maps, and data visualizations.

- Outcome: Reduced the time to draft legally grounded, visually compelling civic advocacy campaigns from hours to seconds, successfully bridging the gap between grassroots neighborhood needs and City Council funding.

---

## 🚀 Running it

```bash
pip install -r requirements.txt
cp .env.example .env      # then fill in your keys
streamlit run app.py
```

Both agents are **pages of one Streamlit app**. They exchange the selected
record through `st.session_state`, which is per browser session, so running the
pages as two separate `streamlit run` processes would leave them unable to pass
anything between each other. Always start from `app.py`.

| Variable | Required | Purpose |
| --- | --- | --- |
| `GEMINI_KEY` / `GEMINI_API_KEY` | Yes | Intent extraction, narrative, and image generation |
| `NYC_TOKEN` | No | NYC Open Data app token; without it Socrata throttles requests hard |

Tests: `pip install -r requirements-dev.txt && pytest`
Live data check: `python scripts/smoke_test.py` (network only, no keys needed)

---

## 🧭 How the pipeline works

1. **Needs Agent** (`pages/1_Needs_Agent.py`) turns a plain-language concern
   into a keyword and borough, queries the Register of Community Board Budget
   Requests, and ranks the requests the city declined, deferred, or deflected.
   You pick which record to pursue.
2. **Evidence Agent** (`pages/2_Evidence_Agent.py`) counts collisions,
   injuries, and 311 complaints near that record over a radius and time window
   you choose, then drafts a campaign that cites only those figures.

### Reading the output honestly

- **Counts are exact, not sampled.** Totals come from server-side SoQL
  aggregates. Counting returned rows instead silently caps at the query limit:
  a 500m circle around 4th Ave & 86th St holds 17,283 311 records since 2024, so
  a `LIMIT 5000` fetch reported 5,000 and understated it by 71%.
- **A failed lookup is never rendered as zero.** If city data cannot be
  retrieved the campaign is not generated, because "no data" and "no harm" are
  different claims and only one of them helps a resident.
- **"Deferred" is not "denied."** A response asking for further study is a
  deferral. These are labelled separately, because presenting a deferral as a
  funding refusal overstates the case being made to a council member.
- **Only the newest response per request is used.** The register republishes
  every request each budget cycle (95,389 rows for 32,599 distinct tracking
  codes), and a request's response changes between cycles, so older snapshots
  are dropped to avoid quoting a stale excuse as the city's current position.
- **Generated images are illustrations,** not photographs of the location, and
  carry no evidentiary weight.
- **Map pins may be approximate.** Only 2,447 of 95,389 rows carry
  coordinates. The rest are geocoded from free-text address fields, and results
  that land outside the record's own borough are discarded rather than shown.

### A trap in this dataset: borough codes are alphabetical

The Register of Community Board Budget Requests numbers boroughs
**alphabetically**, not with the standard NYC borough codes:

| `boro` | Borough | Standard NYC code would say |
| --- | --- | --- |
| `1` | Bronx | Manhattan |
| `2` | Brooklyn | Bronx |
| `3` | Manhattan | Brooklyn |
| `4` | Queens | Queens |
| `5` | Staten Island | Staten Island |

Assuming the standard codes returns the wrong borough for three of the five, and
does so silently: a Brooklyn search answers with Manhattan records. Verified
against all 95,389 rows — every row whose address text names "Bronx" is
`boro=1` and every row naming "Brooklyn" is `boro=2`, and community board
numbers agree (only `boro=2` reaches board 18, which only Brooklyn has).

The register's own derived columns (`latitude`, `longitude`, `nta`, `postcode`,
`council_disctrict`) were generated under the standard-code assumption, so for
boroughs 1–3 they can point at the wrong borough: a row reading
`"PS 138, Bronx, NY"` carries NTA `MN1102` and zip `10035`, both in Manhattan.
Stored coordinates are therefore screened against the record's borough via the
NTA prefix and dropped when they disagree.

---

## 📂 NYC Open Data Sources
- Community Board Budget Requests
- 311 Service Requests (2010–Present)
- Motor Vehicle Collisions – Crashes
- NYPD Complaint Data (Historic)
- NYC Capital Project Tracker
- Housing Maintenance Code Complaints (HPD)
- DOB Complaints Received
- NYC Parks Properties
- Street Tree Census
- NYC Pedestrian Counts

---

## ✨ Features
- 🤖 Natural-language search over dormant municipal budget requests
- 📊 Exact, citable collision and 311 counts for any location and time window
- 🗳️ Drafted advocacy narratives constrained to the retrieved figures
- 🌐 Community board and council district context for routing a campaign

---

## 👥 Team
- Sitanshu Kushwaha  
- Nobodit Choudhury  

---

## ❤️ Built With Passion
Created during the **Build With AI NYC Hackathon**

---

## ✨ Vision
To bridge the gap between people and policy by leveraging AI for transparency, awareness, and collective action.

---

## 💡 Tagline
*"Empowering voices. Enabling change."*
