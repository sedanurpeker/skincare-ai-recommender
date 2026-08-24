# ADR 0007: Severity Reliability Communication (Not Recalibration)

## Status
Accepted — introduced in Milestone 2 (Routine Builder severity presentation).

## Context
An offline audit of the severity model found that its five concerns are
not equally well-fit, using the existing `concern_report` dataframe already
produced by `concern.train_severity_regressor` (unmodified):

| Concern | MAE | R² |
|---|---|---|
| Sensitivity_Severity | 0.16 | 0.977 |
| Dryness_Severity | 0.23 | 0.980 |
| Pigmentation_Severity | 0.30 | 0.940 |
| Acne_Severity | 1.27 | 0.759 |
| Aging_Severity | 1.12 | **-0.039** |

`Aging_Severity`'s R² is negative: the model performs *worse* than simply
predicting the training set's mean. Root cause (confirmed via correlation
analysis in the audit): `Aging_Severity` correlates strongly with `Age`,
which is not among `concern.py`'s training features (`Skin_Type`,
`Skin_Tone`, `Climate`, `Diet` only).

Before this change, the Routine Builder rendered all five concerns with
identical visual and textual treatment, including a single MAE figure
blended across all five concerns (mean MAE), which understated Aging's
unreliability while slightly overstating uncertainty for the four
well-fit concerns.

## Decision

**Reliability is communicated in presentation, not fixed by recalibrating
or retraining the model.** `concern.py`, `recommender.py`,
`explainability.py`, `evaluation.py`, `bias.py`, `features.py`,
`preprocess.py`, `infrastructure/`, `services/`, `domain/`, and `app.py`
are unmodified by this milestone.

**Threshold: `R² > 0`, defined in `ui/routine/severity.py` as
`R2_RELIABLE_THRESHOLD = 0.0`.** This is deliberately not an arbitrary
quality bar like "R² ≥ 0.5 is a good fit" — it is the mathematical
definition of whether a regression model explains more variance than
simply predicting the target's mean. R² ≤ 0 means the model is no better
(or actively worse) than a naive constant predictor for that target. The
audited values give this a wide, unambiguous margin: Aging sits at -0.039,
the next-lowest value (Acne) sits at 0.759 — no concern falls anywhere
near the boundary.

Applying this threshold to the audited values produces exactly:
Sensitivity, Dryness, Pigmentation, Acne → **reliable**; Aging → **limited**.

**Aging (and any future concern classified `limited`) is presented
differently, not identically:**
- The 0–10 gauge itself is unchanged (same scale, same color logic, same
  markup) — no new per-concern scale is introduced this milestone.
- The SHAP "why" sentence is suppressed entirely for limited concerns.
  SHAP is explaining which feature the model weighted most — for a model
  with R² ≤ 0, that ranking reflects noise the model fit to, not a real
  pattern, so a "why" explanation would be actively misleading even
  phrased non-causally.
- The per-concern MAE sentence (`performance_note_template`, "this
  estimate has historically been off by about ±X points") is also
  suppressed for limited concerns — stating a specific error figure
  implies the error is meaningfully informative, which it isn't when the
  model has no real relationship to the input.
- Instead, one plain-language sentence (`reliability_limited_note`)
  states that the available profile information doesn't provide enough
  personal signal for this concern, and that the result may reflect a
  general pattern rather than a profile-responsive prediction — without
  the word "confidence," without a percentage, without implying causation.

**The four reliable concerns keep the existing structure**, with one
change: the single blended aggregate sentence (`aggregate_performance_note`,
removed this milestone) is replaced by the same sentence template applied
per-concern, using each concern's own MAE (`components.performance_note`,
which already existed but was previously unused).

## Why not fix the model instead
Adding `Age` (and possibly other currently-unused fields) as a training
feature for Aging is a real, legitimate improvement — but it is a
**data/model change**, with its own retraining, validation, and
column-detection implications, not a presentation change. Bundling it into
a UI-focused milestone would mix two different kinds of risk (model
behavior change vs. text/rendering change) into one review. It is recorded
here as a candidate for a **future, separate Data/Model Enhancement
milestone** — not implemented now.

## Consequences
- **Positive:** the user-facing claim about each concern's estimate now
  matches what the model can actually support, per concern, without any
  retraining risk.
- **Positive:** the reliability classification is a single pure function
  (`classify_reliability`), directly unit-tested against the exact
  audited R² values — no hidden logic, no magic numbers without
  justification.
- **Trade-off:** Aging's card now looks visibly different from the other
  four (no "why," different closing sentence) — a deliberate asymmetry,
  not a bug.
- **Follow-up:** if a future milestone adds Age to the severity model's
  features and Aging's R² crosses back above 0, `classify_reliability`
  will automatically reclassify it as `"reliable"` on the next training
  run — no UI code change required, since the classification reads
  `concern_report` at render time rather than hardcoding which concerns
  are limited.
