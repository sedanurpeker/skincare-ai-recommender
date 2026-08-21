# ADR 0002: Why Services Are Separated From UI

## Status
Accepted — introduced in Milestone 0 of the Personalized Routine Builder feature.

## Context
`app.py` currently combines three responsibilities in one file: Streamlit
widget rendering, model-artifact orchestration (train-or-load, caching), and
(implicitly, wherever a tab calls `predict_severity`/`cold_start_recommend`
directly) business logic. This is fine for a single-surface Streamlit app,
but the roadmap calls for a REST API (FastAPI) and, eventually, a PDF export
and mobile client reusing the *same* prediction/recommendation logic. Logic
embedded in Streamlit callbacks cannot be called from a FastAPI request
handler without copy-pasting it.

## Decision
Introduce `skincare/services/` as a package of focused, single-purpose
modules — `severity_service.py`, `recommendation_service.py`,
`report_service.py` — each exposing plain functions that take domain objects
and trained artifacts as arguments and return domain objects. No service
function imports `streamlit`, reads `st.session_state`, or calls
`st.cache_*`. A deliberately *not* introduced alternative was a single
catch-all `service.py`: that would have recreated the same
mixed-responsibility problem `app.py` already has, just in a new file.

Caching remains a UI/infrastructure concern: `@st.cache_resource` wraps calls
into `infrastructure/model_loader.py` (see ADR 0001) in `app.py`; the
services themselves are stateless functions over already-trained artifacts.

## Consequences
- **Positive:** a future FastAPI endpoint (e.g. `POST /report`) calls
  `report_service.build(...)` directly — the exact function
  `ui/routine/report.py` calls. No duplicated business logic, no adapter
  layer between the API and the ML code.
- **Positive:** each service is unit-testable with plain pytest fixtures
  (see `tests/test_severity_service.py` etc.) with no Streamlit test harness
  required.
- **Trade-off:** three small files instead of one; accepted because each
  file maps to one bounded responsibility (severity / recommendation /
  composed report), matching the single-responsibility principle already
  used elsewhere in this codebase (e.g. `bias.py`'s two clearly separated
  concerns).
