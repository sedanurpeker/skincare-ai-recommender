# ADR 0001: Why a Domain Layer Exists

## Status
Accepted — introduced in Milestone 0 of the Personalized Routine Builder feature.

## Context
Before this change, data moved through the system as plain `dict`s and
tuples: `predict_severity()` returned `{concern_name: value}`,
`cold_start_recommend()` returned `[(product_id, score), ...]`, and SHAP
explanations were `{concern_name: [{"feature": ..., "shap_value": ...}]}`.
This worked well for a single-consumer Streamlit app, where each function's
output is immediately rendered by the caller that requested it.

It stops working once the same result needs more than one consumer:
a Streamlit tab, a PDF export, a FastAPI JSON response, and (eventually) a
mobile client all need the *same* severity/recommendation result, but a raw
dict has no enforced shape, no type checking, and — critically — no place to
attach cross-cutting metadata like `model_version` or `generated_at` without
every consumer agreeing informally on extra dict keys.

## Decision
Introduce `skincare/domain/`: a small set of frozen (immutable) dataclasses
— `UserProfile`, `SeverityPrediction`, `RoutineRecommendation`, `SkinReport`,
etc. — with no dependency on Streamlit, FastAPI, or any other framework.
Existing modules (`concern.py`, `recommender.py`, `explainability.py`) are
**not modified**; the new `services/` layer adapts their existing dict/tuple
returns into domain objects at the boundary.

A specific design choice within the domain layer: explanation objects store
*keys* (`feature_key`, `concern_key`, `shared_ingredient_keys`) rather than
pre-rendered sentences. Turning a key into a display string in a given
language is a rendering decision, not a domain fact — keeping it out of the
domain object is what makes the same `SkinReport` reusable by an English UI,
a Turkish UI, and a PDF export without re-running inference. See
`skincare/i18n/` for where that key-to-string mapping is intended to live.

## Consequences
- **Positive:** one typed, testable representation of "a severity
  prediction" / "a routine recommendation" / "a skin report" that every
  consumer (UI, API, export, tests) can rely on.
- **Positive:** `SkinReport` can carry provenance (`model_version`,
  `dataset_version`) without polluting the functions that produce the raw
  numbers.
- **Trade-off:** an extra translation step (`services/`) between the
  existing ML modules and their consumers. Accepted because that step is
  small, pure, and independently testable — see ADR 0002.
- **Non-goal:** this is not a rewrite of `concern.py`/`recommender.py`/
  `explainability.py`. Those remain the source of truth for the actual ML
  logic; the domain layer only gives their outputs a stable shape.
