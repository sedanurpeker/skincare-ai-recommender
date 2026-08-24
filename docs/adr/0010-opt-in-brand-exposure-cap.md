# ADR 0010: Opt-In Brand Exposure Cap (Fairness/Exposure Intervention Only)

## Status
Accepted — Milestone 3.3. This document governs `recommender.
apply_brand_exposure_cap`, `cold_start_recommend`'s optional
`n_candidates` parameter, and `recommendation_service.recommend_routine`'s
optional `brand_exposure_cap` parameter.

## Context and evidence chain (Milestones 3.2.2–3.2.6)

An offline research investigation (never touching production code) found
that adding profile-affinity signals (Skin_Type, Skin_Tone, Climate, Diet,
Brand) to the content-based recommender's scoring could improve NDCG in
some configurations, but the strongest single-signal variant produced
**severe brand concentration**: one brand received 86–92% of all
recommendation slots across a 300-user sample, with 1–3 of 5 brands
receiving zero exposure entirely.

A candidate mitigation — a deterministic, per-list cap of 30% (max 3 of 10
slots) per brand, applied as a **post-score reranking layer** over the
existing scores, not a change to the scorer itself — was found to reduce
concentration dramatically and consistently: HHI (a standard concentration
index) fell from ~0.80 to ~0.229 across every one of 4 tested random
seeds (42, 123, 2026, 7), essentially matching the natural, uncapped
baseline's own HHI (~0.201). Zero-exposure brands were eliminated in every
seed tested, and single-brand recommendation lists (which occurred for
17.7–37.3% of users under the uncapped brand-affinity variant) were
reduced to exactly 0% — a mathematical guarantee of the cap's
construction (max 3 of 10 slots per brand requires ≥4 distinct brands to
fill a list), not merely an empirical observation.

**Critically, the same multi-seed investigation found the cap's effect on
ranking quality (NDCG/MAP) to be statistically indeterminate**: the mean
NDCG/MAP difference between the capped and uncapped variants was smaller
than its own standard deviation across seeds, and individual seeds showed
the capped variant beating, matching, or losing to both the uncapped
variant and the original content-only baseline, with no consistent
direction. Root-cause analysis traced this to the dataset's structural
sparsity (an average of ~1 positive test interaction per user), which
produces single-digit-to-low-double-digit raw "hit" counts across a
~280-user evaluation sample — small enough that ordinary sampling noise,
not a real quality difference, plausibly explains the seed-to-seed swings
observed. This was independently corroborated: neither the test set's
brand composition nor the underlying profile-affinity tables were found
to vary meaningfully across seeds, ruling out those as alternative
explanations.

## Decision

**This feature is a fairness/exposure control, not a ranking-quality
improvement, and must never be described, documented, or marketed as
one.** It is justified on the fairness evidence alone (Milestone 3.2.6's
decision A), independent of any relevance claim.

### Architecture: post-score reranking, existing scorer untouched

- `apply_brand_exposure_cap(candidates, brand_lookup, k, max_brand_fraction=0.3)`
  is a new, pure, standalone function in `recommender.py`. It takes an
  already-ranked `(Product_ID, score)` list and returns a re-selected/
  reordered subset — **scores are never recomputed, renormalized, or
  modified**; only which candidates are chosen and in what order changes.
- `cold_start_recommend` gained one new optional parameter, `n_candidates:
  int | None = None`. When unset (the default, used by every existing
  caller), behavior is byte-identical to before this milestone — verified
  directly by test (`test_n_candidates_none_is_byte_identical_to_before`).
  When set to a value greater than `k`, it returns more of the *same*
  already-computed ranking (neighbor selection, similarity computation,
  and score values are entirely unchanged) — purely a truncation-point
  change, giving a caller a larger pool to apply the cap over.
- `recommendation_service.recommend_routine` gained one new optional
  parameter, `brand_exposure_cap: bool = False`. Default `False` reproduces
  exactly the pre-Milestone-3.3 code path (verified by test against a
  direct `cold_start_recommend` call with no `n_candidates`). When `True`,
  it requests a larger candidate pool and applies the cap before building
  the final product/explanation lists.

### Why this scope, and not others

- `app.py`, the UI, `evaluation.py`, `features.py`, `domain/`, and every
  dataset file are unmodified — this milestone builds the underlying
  capability only. No UI toggle exists yet; exposing this to end users is
  a distinct, later decision.
- `recommend_for_existing_user` (used only by Tab 1, via `app.py` directly,
  never through `recommendation_service.py`) is untouched. The cap
  function is agnostic to how scores were produced and could be applied to
  that path later with no further scorer changes — but that integration
  is explicitly out of scope here.
- The cap is a **greedy, score-order-preserving selection** (deterministic:
  same input always produces the same output), not the round-robin/
  alphabetical-rotation strategy investigated and rejected in the
  underlying research (labeled V9) — that approach was found to reduce
  ranking quality more than this one, without a compensating fairness
  advantage.

## Known, explicitly stated limitations

- **This is a meaningful reranking intervention, not a minor tweak.** When
  enabled, research measurements found an average of ~6.7 of 10 slots
  change relative to the uncapped ranking, with 97%+ of changed slots
  replaced by a different brand's product, and 100% of evaluated users'
  lists affected in some way across every seed tested. Any future
  user-facing description of this feature must reflect this — it
  substantially reshapes the recommendation list's composition.
- **Catalog coverage remains below the original baseline.** The capped
  variant roughly doubles the uncapped brand-affinity variant's coverage
  but does not recover the unmodified content-only scorer's much broader
  natural catalog usage (~0.94 vs ~0.27 in research measurements) — the
  cap fixes concentration, not overall catalog breadth.
- **No ranking-quality claim is made or implied anywhere in this
  feature's code, tests, or documentation.** The relevance effect is
  honestly indeterminate given this dataset's current interaction
  density, not neutral-by-assumption.
- **Open Beauty Facts (ADR 0008) remains the longer-term path** to a
  genuine diversity/coverage fix — richer real ingredient and category
  data addresses the root cause (a 5-token ingredient vocabulary) this
  cap only partially compensates for at the presentation layer.

## Consequences
- **Positive:** a measurable, stable, low-variance fairness improvement is
  now available as an explicit, well-tested, opt-in capability, with zero
  risk to any existing caller's behavior.
- **Positive:** the implementation is fully reversible — since no existing
  default changed and nothing currently calls the new code paths with
  the feature enabled, disabling or removing it requires no migration.
- **Trade-off:** the feature currently has no UI exposure, so it provides
  no user-facing value until a separate decision is made to surface it —
  intentional, to keep this milestone's blast radius small and reviewable.
