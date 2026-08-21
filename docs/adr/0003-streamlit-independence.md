# ADR 0003: Why Business Logic Is Streamlit-Independent

## Status
Accepted — introduced in Milestone 0 of the Personalized Routine Builder feature.

## Context
Streamlit is a UI rendering framework with its own execution model: a script
re-runs top-to-bottom on every user interaction, state is threaded through
`st.session_state`, and caching is done via `@st.cache_data`/
`@st.cache_resource` decorators. None of this is relevant to *what* a
severity prediction or a recommendation is — it is only relevant to *how* a
web page displays one. The roadmap's next steps (FastAPI service, PDF
export, mobile client) all need the "what" without the "how."

## Decision
Enforce a one-directional dependency rule: `skincare/domain/` and
`skincare/services/` may never import `streamlit`; `skincare/ui/` (the
Streamlit-specific rendering package, introduced starting Milestone 1) and
`app.py` may import both `domain`/`services` and `streamlit`. This is
verified mechanically, not just by convention: a CI-enforced check greps
`domain/` and `services/` for `import streamlit` / `from streamlit` and fails
the build if either is found (see `tests/test_architecture_boundaries.py`,
added in Milestone 0).

## Consequences
- **Positive:** `services/report_service.py` (and everything it composes)
  can be imported and called from a plain Python process — a FastAPI app, a
  pytest test, a one-off script — with no Streamlit runtime present.
- **Positive:** the boundary is enforced by a test, not just documentation,
  so a future contributor adding a quick `st.info(...)` inside a service
  function (understandably tempting, since it's the fastest way to debug
  from inside a Streamlit run) gets caught in CI rather than silently
  coupling the layers.
- **Trade-off:** UI-facing conveniences (spinners, progress bars, session
  state) must be handled in `ui/`/`app.py`, one layer up from where the
  actual computation happens. Accepted as the correct trade for reusability.
