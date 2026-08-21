# ADR 0004: Why Dataclasses Were Chosen for Domain Objects

## Status
Accepted — introduced in Milestone 0 of the Personalized Routine Builder feature.

## Context
The domain layer (ADR 0001) needs a concrete way to represent `UserProfile`,
`SeverityPrediction`, `RoutineRecommendation`, `SkinReport`, etc. The rest of
this codebase already uses `@dataclass` consistently for structured results
(`data.ColumnMap`, `recommender.RecommenderArtifacts`,
`concern.ConcernArtifacts`, `evaluation.EvalResult`), so the question was
whether to continue that pattern or introduce something new (a plain dict, a
`TypedDict`, or a validation library such as Pydantic).

## Decision
Use `@dataclass(frozen=True)` for all domain objects, consistent with the
existing codebase convention, with these specific choices:

- **`frozen=True`**: domain objects represent a point-in-time result (a
  prediction, a report). Making them immutable prevents a rendering layer
  from accidentally mutating a cached/shared instance — relevant once
  `report_service.build()` results start getting cached in
  `st.session_state` (a later milestone) and reused across reruns.
- **Plain dataclasses over `TypedDict`**: dataclasses give real objects with
  methods (`SeverityPrediction.score_for(...)`,
  `UserProfile.to_feature_dict(...)`), which a `TypedDict` cannot; this
  avoids scattering small helper functions across the codebase for lookups
  every consumer needs.
- **Plain dataclasses over Pydantic, for now**: Pydantic would add real value
  once a FastAPI layer exists (automatic request/response validation,
  OpenAPI schema generation) and is a natural upgrade path then — a
  dataclass and a Pydantic `BaseModel` with the same fields are easy to
  convert between, or FastAPI can wrap dataclasses directly. Introducing it
  now, before there is a request boundary that needs validation, would add a
  dependency with no corresponding benefit yet.

## Consequences
- **Positive:** zero new dependencies for this milestone; consistent with
  every other structured type already in the codebase.
- **Positive:** `frozen=True` gives free equality/hashability, which later
  UI-layer "don't re-run inference if the profile hasn't changed" caching
  can rely on directly.
- **Trade-off:** no runtime validation (e.g. "is `skin_type` one of the
  known categories?") is enforced by the dataclass itself today. This is
  acceptable because the existing OHE-based models already handle unknown
  categories gracefully (`handle_unknown="ignore"`, see
  `tests/test_concern.py::test_predict_severity_handles_unseen_category`);
  stricter validation can be added at a future UI-layer quiz boundary or via
  a future Pydantic layer without changing the domain objects themselves.
