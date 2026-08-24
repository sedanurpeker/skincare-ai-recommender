# ADR 0008: Recommendation Catalog Strategy

## Status
Accepted — research/documentation output of Milestone 3 (decision phase only;
no code, dataset, dependency, UI, or configuration change accompanies this
ADR).

## Context
Milestone 3's research phase inspected the current recommendation
architecture and evaluated three previously-identified candidates for
improving recommendation quality: Open Beauty Facts (a real, openly
licensed product database), the Sephora Products and Skincare Reviews
dataset (found in earlier research but blocked on licensing), and adding
`Age`/`Hormonal_Status` to the severity model's feature set. This ADR
records the resulting decisions and the reasoning behind them, so a future
milestone that revisits any of these has a concrete, reviewed reference
instead of re-deriving the analysis.

**Everything described under "researched future options" below is
analysis, not implementation.** No file outside this ADR was created or
modified as part of Milestone 3.

## 1. Current recommendation architecture (implemented today)

- **`data.py`**: `ColumnMap` (a dataclass) auto-detects `user_id`,
  `product_id`, `rating`, `ingredients`, plus the four severity-model
  categorical columns (`skin_type`, `skin_tone`, `climate`, `diet`) and
  `severity_cols`, via `detect_columns()`. It has **no `category`,
  `brand`, or `price` field** — `Brand`/`Price` are read directly by
  column-name string checks elsewhere (e.g.
  `services/recommendation_service.py`'s `_price_map`/`_brand_map`
  helpers, which check `"Price" in products.columns`), not through the
  auto-detection system.
- **`features.py`**: `build_item_features()` builds item vectors from a
  single free-text ingredients column only (TF-IDF by default, optional
  word2vec/sbert). There is no categorical item-feature path analogous to
  `build_user_features()`'s `OneHotEncoder` — no code exists today that
  turns a product category into a model feature.
- **`recommender.py`**: `RecommenderArtifacts` plus `_build_basic_id_maps`
  require product IDs to be integer-castable (`products[colmap.product_id]
  .astype(int)`). The module's own design (documented in its top-of-file
  docstring) is explicitly feature-based cold-start, not identity
  memorization, via `cold_start_recommend()`.
- **`evaluation.py`**: `train_test_split_interactions()` performs a
  user-based leave-N-out split entirely on `interactions.csv`, with a
  `min_interactions_per_user` floor. Precision/Recall/NDCG/MAP are all
  computed against this same interaction history.
- **`domain/recommendation.py`**: `RecommendedProduct(product_id, score,
  brand, price)` has no `category` field.
- **`services/recommendation_service.py`**: `recommend_routine()` composes
  `recommender.cold_start_recommend` with
  `explainability.explain_recommendation_by_ingredient_overlap`; no
  category-aware logic exists.
- **Current dataset**: `products.csv` (600 rows: `Product_ID, Brand,
  Price, Ingredients`, `Product_ID` sequential `0`–`599`) and
  `interactions.csv` (75,000 rows: `User_ID, Product_ID, User_Rating`),
  both synthetic.

**Why the current dataset remains the controlled benchmark:** every
severity/recommendation-quality finding from Milestones 2 and 3 depended
on this dataset's properties being exactly known and reproducible —
most concretely, the deterministic `Aging_Severity = 0.3 × max(0, Age −
35)` relationship (re-verified this session against all 15,000 rows,
max residual 4.4×10⁻¹⁶) and the confirmed per-concern R²/MAE values
behind ADR 0007's reliability classification. Replacing or silently
altering this dataset would invalidate the basis for those decisions.
It is kept as-is specifically *because* its behavior is fully
characterized, not despite that being inconvenient.

## 2. Open Beauty Facts — approved only as a potential separate/additive catalog

Open Beauty Facts (ODbL-licensed, license confirmed directly from the
source in earlier research) is a real, openly-licensed product database
with genuine ingredient and category richness — a real improvement over
the current dataset's 5-token ingredient vocabulary and complete absence
of any category field.

It is **not** approved for merging into the current dataset, for three
concrete, architecture-level reasons:

- **No confirmed interaction/rating data.** Open Beauty Facts is a
  label/ingredient database, not a retail or review platform. No rating,
  review, or user-interaction field exists in anything examined so far.
- **No price field.** `RecommendedProduct.price` and the existing
  `_price_map` pattern would simply return nothing for these products —
  a real capability loss, not a blocker, but worth naming.
- **Cannot safely be merged with the current synthetic
  interactions/evaluation pipeline.** `evaluation.py`'s metrics are
  computed entirely from `interactions.csv`. Adding Open Beauty Facts
  products into `products.csv` while keeping `interactions.csv`
  unchanged would leave those products with zero real interaction
  history — any evaluation metric touching them would be either
  meaningless or would require fabricating synthetic interactions for
  real products, which is incompatible with this project's established
  data-honesty standard.

**Potential future path (not implemented, not scheduled):** a *separate*
ingredient-similarity/catalog surface, using only Open Beauty Facts'
ingredient text for content-based similarity, explicitly never fed into
`evaluation.py`'s collaborative-filtering metrics and clearly labeled in
any UI as a distinct dataset from the benchmark.

**Explicit caveat on completeness:** no live Open Beauty Facts sample was
obtained in this environment (network access to the relevant API/export
endpoints was unavailable in this sandbox in an earlier research session).
Nothing in this ADR should be read as confirming Open Beauty Facts'
row-level field completeness, missingness rate, or exact schema — only
its documented license and general structure, from the source's own
published material.

## 3. Sephora Products and Skincare Reviews — remains blocked

The Sephora dataset has strong architectural fit (real `category`,
`price`, `rating`, and reviewer-level `skin_type`/`skin_tone` fields that
map conceptually onto the concepts `ColumnMap` already models) and would,
if usable, be the first candidate offering genuine, non-synthetic
interaction data — something Open Beauty Facts cannot provide.

**It remains blocked strictly on licensing.** The dataset's own license
was never confirmed through any tool or channel available in this
environment. **The MIT license found belongs to a separate scraper/analysis
code repository and must not be presented, cited, or treated as the
dataset's own license** — that distinction was established and must be
preserved. No further Sephora work is proposed until the dataset's actual
license is confirmed directly (e.g., by a person with an authenticated
Kaggle session).

## 4. Age / Hormonal_Status promotion — deferred

Re-verified this session directly against the current `data/users.csv`:
the exact relationship `Aging_Severity = 0.3 × max(0, Age − 35)` holds for
all 15,000 rows to floating-point precision. `concern.py`'s `feat_cols`
(currently `skin_type`, `skin_tone`, `climate`, `diet`) does not include
`Age`.

- **Age → Aging is a deterministic synthetic construction, not a
  modeling opportunity.** If `Age` were added as a feature, the model
  would not be *learning* a real-world pattern — it would be
  reconstructing an exact, injected formula already fully known from the
  data itself. Framing this as "improving the model" would misrepresent
  what happened.
- **Hormonal_Status → Acne is a legitimate, if partial, modeling signal**
  — real residual variance remains even after accounting for it, unlike
  Aging's fully-deterministic relationship — but `Hormonal_Status`
  includes sensitive, health-adjacent categories (e.g. PCOS, pregnancy
  status). Whether to ever collect this in the product's quiz is a
  separate product/privacy decision, not something this ADR or any prior
  ML experiment resolves.

**Neither is implemented in this milestone.** `concern.py`, `users.csv`,
and the quiz remain unchanged.

## 5. Future architectural surfaces (would need to change if pursued later — not implemented)

If a future milestone pursues a separate Open Beauty Facts catalog
surface, Sephora integration (post license resolution), or Age/
Hormonal_Status promotion, the following surfaces are where changes
would concretely land — recorded here as a scoping reference, not a
commitment:

- **`ColumnMap` (`data.py`)**: would need a new optional `category` field
  (and, for Sephora specifically, fields for `rating`/reviewer profile
  attributes already partially covered by existing fields).
- **Product feature construction (`features.py`)**: would need a new
  categorical item-feature path (no current analogue to
  `build_user_features`'s OHE approach exists for products).
- **Domain recommendation model (`domain/recommendation.py`)**: would
  need a `category` field on `RecommendedProduct` (and possibly a
  distinct type for a non-price-bearing product, if Open Beauty Facts
  products are ever surfaced directly).
- **Recommendation service (`services/recommendation_service.py`)**:
  would need category-aware logic, and a decision on how (or whether) to
  blend a real-interaction dataset (Sephora, if unblocked) with the
  current synthetic one.
- **Evaluation/data separation**: would need an explicit mechanism to
  prevent any externally-sourced, interaction-free catalog from being
  silently included in `evaluation.py`'s metrics — the core risk
  identified in Section 2.

## 6. Summary: current vs. researched vs. deferred

| | Status |
|---|---|
| Current dataset as controlled benchmark | **Implemented today** |
| Existing recommender/evaluation architecture (Sections A above) | **Implemented today** |
| Open Beauty Facts as a separate catalog surface | **Researched; not implemented; not scheduled** |
| Sephora integration | **Researched; blocked on unresolved licensing; not implemented** |
| Age/Hormonal_Status as severity features | **Researched; explicitly deferred; not implemented** |
| `ColumnMap`/`features.py`/`domain/`/`services/` extensions (Section 5) | **Scoped for reference only; no code written** |

## Consequences
- **Positive:** future work on any of these three tracks has a concrete,
  reviewed starting point instead of re-litigating the same research.
- **Positive:** the controlled-benchmark property of the current dataset
  is now explicitly documented as a deliberate choice, not an oversight,
  reducing the risk of a future contributor "fixing" it by replacing the
  dataset without realizing what that would invalidate.
- **Trade-off:** none of the three tracks' real value (richer ingredients,
  real interactions, a stronger Acne signal) is realized yet — this ADR
  is a decision to wait for the right conditions (a real sample, a
  confirmed license, a resolved product/privacy question) rather than to
  proceed now.
