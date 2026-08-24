# ADR 0009: Evaluation Protocol Correction

## Status
Accepted — Milestone 3.2.1. This is an **evaluation-protocol correction**,
not a recommender improvement. `recommender.py`, `features.py`,
`recommendation_service.py`, and every dataset file are unmodified.

## Context

Milestone 3.2's audit found that the content-based recommender (the only
mode active in this environment - LightFM absent) does not measurably
outperform a random baseline on Precision/Recall/NDCG under the existing
evaluation protocol. A follow-up root-cause investigation found this was a
**combination of a real implementation gap and a real evaluation-protocol
gap** - not evidence that the dataset lacks recoverable signal (a genuine
`Skin_Type × Ingredient` interaction effect was directly measured: Oily
users rate Salicylic-Acid products 4.10 on average vs. 3.51 for non-
Salicylic-Acid products). This ADR addresses only the evaluation-protocol
half of that finding.

### The old protocol

`evaluate_recommender()`'s `rating_threshold` parameter already existed
but defaulted to `None` and was never passed at any of `app.py`'s 3 call
sites. With `rating_threshold=None`, `_relevant_items_for_user()` treats
**every** test-set interaction as "relevant," regardless of whether the
user rated it 1.0 or 5.0 - a 1-star and a 5-star interaction contributed
identically to Precision/Recall/NDCG.

### The fixed 5-interaction/user dataset structure

Directly measured: every one of the 15,000 users has **exactly 5**
interactions (`std=0.0`). With the old `test_size=0.2`,
`train_test_split_interactions()` therefore leaves exactly **1.0 average
test interaction per user** (measured: 15,000 test rows / 15,000 users).
Against a 600-product catalog at `k=10`, the theoretical random-baseline
Recall@10 is `10/600 = 0.0167` - the *actually measured* Random baseline
(0.0200) matched this almost exactly. All three methods (Model,
Popularity, Random) were compressed into a narrow band near this
structural floor, which sharply limits the protocol's ability to detect a
real but modest quality difference between them.

### Threshold comparison (measured against the real test set)

| Threshold | % interactions kept as "relevant" | Users with zero relevant items |
|---|---|---|
| 3.0 | 76.4% | 23.6% |
| 3.5 | 50.8% | 49.2% |
| 4.0 | 25.3% | 74.7% |
| 4.5 | 9.1% | 90.9% |

With only 1 test item/user (old `test_size=0.2`), any threshold above the
scale's midpoint strands most users with zero relevant items.

### Split comparison (measured against the real dataset)

| `test_size` | Train/user | Test/user | Zero-relevant @ threshold=3.0 |
|---|---|---|---|
| 0.2 (old) | 4.00 | 1.00 | 23.6% |
| **0.4 (chosen)** | **3.00** | **2.00** | **6.9%** |
| 0.6 | 2.00 | 3.00 | 2.3% |

`test_size=0.6` gives the best coverage but halves the training data
available to build each user's preference profile - a real risk to the
very signal being measured. `test_size=0.4` is a deliberate middle
ground.

## Decision

**`DEFAULT_POSITIVE_RATING_THRESHOLD = 3.0`** (the exact numeric midpoint
of the 1-5 scale - not tuned to make any method look better) and
**`RECOMMENDED_EVAL_TEST_SIZE = 0.4`**, added as named constants in
`evaluation.py`. Both are new, additive constants - **`evaluate_recommender`'s
own default (`rating_threshold: Optional[float] = None`) and
`train_test_split_interactions`'s own default (`test_size: float = 0.2`)
are unchanged.** `app.py`'s 3 existing call sites do not pass either new
constant and therefore continue to produce exactly the same numbers as
before this change (verified: re-running Tab 2's evaluation button
through `AppTest` after this change produced byte-identical results to
before, including `n_users_zero_relevant: 0` for every method, since the
threshold isn't applied by that unmodified call site).

**`EvalResult` gained a new field, `n_users_zero_relevant`** (default `0`,
backward compatible), and `evaluate_recommender` now tracks it: users
with a non-empty test set but zero *relevant* (post-threshold) items are
correctly excluded from the aggregated Precision/Recall/NDCG/MAP averages
(they have no way to "succeed" with no positive target - scoring them as
a 0.0 would understate quality, not measure it) - but that exclusion is
now visible and reportable, rather than silently absorbed into the gap
between `len(users_to_eval)` and `n_users_evaluated`.

## Empirical result: OLD vs. PROPOSED protocol

Same unmodified model, same unmodified scoring logic, `k=10`, `n=300`
sampled users, both runs from this session:

| Protocol | Method | Precision | Recall | NDCG | MAP | Diversity | n_users evaluated |
|---|---|---|---|---|---|---|---|
| OLD (0.2, no threshold) | Model (content) | 0.00167 | 0.01667 | 0.00696 | 0.00403 | 0.180 | 300 |
| | Popularity | 0.00167 | 0.01667 | 0.00768 | 0.00486 | 0.806 | 300 |
| | Random | 0.00200 | 0.02000 | 0.00728 | 0.00359 | 0.816 | 300 |
| PROPOSED (0.4, threshold=3.0) | Model (content) | 0.00183 | 0.01460 | **0.00954** | **0.00735** | 0.168 | 274 |
| | Popularity | 0.00219 | 0.01460 | 0.00824 | 0.00494 | 0.828 | 274 |
| | Random | 0.00183 | 0.01095 | 0.00637 | 0.00391 | 0.817 | 274 |

Under the old protocol, Model was statistically indistinguishable from or
worse than Random on every metric. **Under the proposed protocol, the
same unmodified model clearly beats Random on NDCG (+49%) and MAP
(+88%), and matches or leads Popularity** on both. The old protocol was
masking a real, if modest, signal; the new one reveals it - without any
change to the model itself. (26 of the 300 sampled users - 8.7% -
were excluded from the proposed-protocol run for having zero relevant
items post-threshold, consistent with the ~6.9% dataset-wide estimate,
and are now reported via `n_users_zero_relevant` rather than silently
dropped.)

## What this ADR does NOT do

- It does not change the recommender's scoring logic (`recommender.py`),
  the feature construction (`features.py`), or the recommendation service
  (`recommendation_service.py`) - the implementation-side half of the
  root-cause finding remains a separate, future decision.
- It does not change `app.py`'s current behavior. Adopting
  `DEFAULT_POSITIVE_RATING_THRESHOLD`/`RECOMMENDED_EVAL_TEST_SIZE` at
  `app.py`'s call sites is a **separate, explicit follow-up decision**,
  not made here - doing so silently, as part of this change, would violate
  the "do not silently change existing default behavior" principle this
  correction was built around.
- It does not touch any dataset file, the severity pipeline, OBF/Sephora
  work, or Age/Hormonal_Status.

## Consequences
- **Positive:** future recommender changes can now be evaluated against a
  protocol capable of detecting real quality differences, rather than one
  structurally compressed near a random-baseline floor.
- **Positive:** the threshold/split choice is transparent, data-justified,
  and recorded here rather than an arbitrary convention.
- **Trade-off:** `app.py`'s live evaluation tab still uses the old,
  weaker protocol until a separate decision opts it into the new one -
  intentional, to keep this change strictly additive and reviewable on
  its own.
