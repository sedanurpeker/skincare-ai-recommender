# AI-Powered Personalized Skincare Recommendation & Analysis

A Streamlit application that recommends skincare products, estimates skin-concern
severity, and explains its own reasoning — built with a layered architecture,
an evaluation methodology that was deliberately audited and corrected mid-project,
and an explicit, tested (opt-in) fairness intervention for product recommendations.

## Problem statement

Given a user's skin profile (skin type, skin tone, climate, diet), the system:
1. Estimates severity for five skin concerns (Acne, Dryness, Pigmentation, Aging,
   Sensitivity) via a regression model, and communicates *how reliable* each
   individual estimate actually is rather than presenting all five with equal
   confidence.
2. Recommends products, with a plain-language explanation for each recommendation
   based on shared ingredients with items the user (or a similar reference user)
   liked.
3. Is evaluated against random and popularity baselines using a documented,
   corrected evaluation protocol — not just trained and shipped without
   measurement.

This project's engineering emphasis is as much on **honest measurement and
documented decision-making** (see the ADR index below) as on the model code
itself — several milestones exist specifically to audit, correct, or deliberately
*not* act on the project's own earlier assumptions.

## Key features

- **6-tab Streamlit application**: recommendations, live evaluation, embedding
  visualization, fairness/bias reporting, an about page, and a guided
  "Routine Builder."
- **Content-based recommendation** (TF-IDF over product ingredients), with an
  optional LightFM hybrid mode if LightFM is installed — the two paths share the
  same evaluation and explanation code.
- **Severity estimation with reliability communication**: a regression model
  estimates severity for 5 concerns; concerns whose model fit is empirically
  weak are visually and textually distinguished from concerns with a genuinely
  predictive model, instead of presenting all five as equally trustworthy.
- **Explainability**: SHAP for severity estimates (when SHAP is installed),
  ingredient-overlap explanations for product recommendations.
- **Corrected, documented evaluation protocol**: Precision@K / Recall@K / NDCG@K
  / MAP@K against random and popularity baselines, using a relevance threshold
  and test split that were themselves audited and fixed after the original
  protocol was found to be under-powered (see [ADR 0009](docs/adr/0009-evaluation-protocol-correction.md)).
- **Two independent fairness analyses**: severity-prediction error balance
  across demographic groups, and recommendation-exposure balance (price, brand
  diversity, product uniqueness) across groups.
- **An opt-in, tested, disabled-by-default brand-exposure fairness control**
  for recommendations — implemented and unit-tested, but not currently invoked
  by the live application (see below).
- **Routine Builder**: a guided 4-question quiz that produces a single combined
  report (estimated severity + a curated 3–5 product routine + plain-language
  explanations), built on the same underlying services as the raw recommendation
  tab.
- **Layered architecture** (`domain` / `services` / `infrastructure` / `ui`)
  with an enforced architecture-boundary test, on top of the original ML modules.
- **120 automated tests**, `ruff`/`mypy` static analysis on the newer layers,
  and a documented history of 10 Architecture Decision Records.

## What this project does NOT claim

To keep this README honest and consistent with the project's own research
findings:
- **No proven ranking-quality improvement is claimed** for the recommender.
  A dedicated research effort (Milestones 3.2.2–3.2.5) found that this
  dataset's structure (very few positive interactions per user) does not
  currently provide enough statistical power to reliably distinguish one
  scoring approach from another across random seeds.
- **The brand-exposure cap does not claim to improve NDCG/MAP.** It is a
  fairness/exposure control only — see below and [ADR 0010](docs/adr/0010-opt-in-brand-exposure-cap.md).
- **This is not a commercially production-ready system.** It is a portfolio/
  research project: a synthetic 600-product catalog, no payment/inventory/
  real-user infrastructure, and several features (see "Deferred / Blocked"
  below) were investigated and intentionally not pursued.
- **No Open Beauty Facts or Sephora data integration exists.** Both were
  researched as potential future data sources; neither was integrated.

---

## Architecture

```
Streamlit UI (src/app.py)
   │
   ├── Tab 1 (raw recommendations) ──► recommender.py directly
   │                                    (pre-dates the layered refactor;
   │                                     not yet migrated to services/)
   │
   └── Tab 6 (Routine Builder) ──► ui/routine/*.py
                                      │
                                      ▼
                                services/
                    (severity_service, recommendation_service, report_service)
                                      │
                          ┌───────────┴────────────┐
                          ▼                         ▼
                     domain/                 infrastructure/
              (UserProfile, SkinReport,      (model_loader: train-or-load
               RoutineRecommendation,         + joblib caching for the
               SeverityPrediction, ...        recommender and severity model)
               — framework-independent,
               no Streamlit import,
               enforced by a boundary test)
                          │
                          ▼
        Original ML modules (unchanged since before the layered
        architecture was introduced): concern.py (severity model),
        recommender.py (LightFM / content-based scoring, cold-start,
        optional brand-exposure cap), features.py, preprocess.py,
        evaluation.py, bias.py, explainability.py
                          │
                          ▼
                  data/*.csv (users, products, interactions)
```

`domain/` and `services/` have zero Streamlit dependency (enforced by
`tests/test_architecture_boundaries.py`), so the same objects that back the
Streamlit UI could in principle back a different frontend without change.
Tab 1 (the original recommendation tab) still calls `recommender.py`
directly rather than through `services/` — a known, intentional asymmetry
recorded in [ADR 0010](docs/adr/0010-opt-in-brand-exposure-cap.md), not an oversight.

## Data / ML pipeline

- **`data.py`**: auto-detects column names from the CSVs (works even if the
  dataset's exact column names vary).
- **`preprocess.py`**: cleans/tokenizes product ingredients.
- **`features.py`**: builds user features (one-hot: skin type/tone/climate/diet)
  and item features (TF-IDF by default; optional Word2Vec/SBERT if those
  libraries are installed).
- **`concern.py`**: trains a `MultiOutputRegressor` to estimate severity for
  the 5 concerns, from the same 4 user features.
- **`recommender.py`**: builds the LightFM hybrid model if LightFM is
  installed, otherwise a content-based cosine-similarity fallback; provides
  cold-start recommendation (for a brand-new profile) and existing-user
  recommendation (for a profile already in the dataset), plus the opt-in
  brand-exposure cap described below.
- **`evaluation.py`**: Precision@K/Recall@K/NDCG@K/MAP@K/Coverage/Diversity,
  computed against random and popularity baselines, using a user-based
  leave-N-out train/test split.
- **`bias.py`**: two separate fairness measurements (severity-error balance;
  recommendation-exposure balance) across demographic groups.
- **`explainability.py`**: SHAP for severity, ingredient-overlap for
  recommendations.

## Recommendation system

- **Content-based mode** is what actually runs unless LightFM is separately
  installed (it is not in `requirements.txt` by default, since it frequently
  fails to build on Windows/Python 3.12 — see `requirements.txt`'s own comment).
  In this mode, recommendations are TF-IDF ingredient-similarity to a user's
  own liked products (existing-user path) or to the average liked-product
  profile of the most similar users (cold-start path).
- **Existing-user path**: Tab 1 only, calling `recommender.recommend_for_existing_user`
  directly.
- **Cold-start path**: both Tab 1 and the Routine Builder (via
  `services.recommendation_service.recommend_routine`), calling
  `recommender.cold_start_recommend`.
- **Opt-in brand-exposure cap** (`recommender.apply_brand_exposure_cap`,
  wired through `recommend_routine`'s `brand_exposure_cap` parameter):
  a deterministic, post-score reranking step that caps any single brand at
  30% of a recommendation list. **Implemented, unit-tested (see
  `tests/test_recommender.py`), disabled by default, and not currently
  invoked anywhere in the live application** — `app.py` never sets
  `brand_exposure_cap=True`. It exists as a validated capability, not a
  shipped feature. Research (documented in [ADR 0010](docs/adr/0010-opt-in-brand-exposure-cap.md))
  found it reliably and consistently reduces brand concentration across
  multiple random seeds, but its effect on ranking quality (NDCG/MAP) was
  found to be statistically indeterminate at this dataset's scale — the cap
  is presented and tested strictly as a fairness control, never as a quality
  improvement.

## Evaluation methodology (current, live protocol)

- **40% of each user's interactions are held out for testing** (a user-based
  leave-N-out split; users with too few interactions stay entirely in the
  training set).
- **A rating of 3.0 or higher is treated as a "positive"/relevant interaction**
  for Precision/Recall/NDCG/MAP purposes; lower ratings are not counted as a
  successful recommendation.
- Users left with zero positive interactions in their held-out test set are
  excluded from the ranking metrics (rather than being silently scored as a
  failure) — the excluded-user count is itself reported in the results table
  as `n_users_zero_relevant`.
- This is the protocol actually used by both the live Tab 2 UI and
  `scripts/run_evaluation.py`, not merely available-but-unused — see
  [ADR 0009](docs/adr/0009-evaluation-protocol-correction.md) for the audit
  that led to it, including why the original 20%-split/no-threshold protocol
  was found to be statistically under-powered.
- The same evaluation code (`evaluation.py`) works with either the LightFM or
  content-based scoring mode, so evaluation results are comparable across modes.

## Fairness / exposure analysis

Two intentionally separate measurements, because good performance on one does
not imply good performance on the other:
1. **Severity-error balance**: is the severity regression model's error (MAE)
   similar across demographic groups (skin tone, budget level, diet, climate)?
2. **Recommendation-exposure balance**: are the products actually recommended
   to different groups similar in price, brand diversity, and uniqueness?

Both are reported in Tab 4, with an automatic plain-language summary.

## Routine Builder

A guided, single-screen 4-question quiz (skin type, skin tone, climate, diet —
the exact fields the severity/recommendation models use) that produces one
combined report:
- Estimated severity for all 5 concerns, each labeled with a plain-language
  level (not a raw score presented as a diagnosis); concerns with a
  statistically weak underlying model are explicitly flagged as such rather
  than shown identically to well-supported ones.
- 3–5 recommended products with a plain-language "why this?" explanation.
- A permanent, visible disclaimer that this is an AI estimate, not a medical
  diagnosis.

Built on `services/report_service.py`, composing the same `severity_service`
and `recommendation_service` used elsewhere in the codebase — not a separate,
parallel implementation.

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-dev.txt   # optional: needed only to run tests/ruff/mypy
```

LightFM is intentionally not in `requirements.txt` (see the comment in that
file) — the application automatically falls back to content-based scoring if
it's absent. Install it separately (`pip install lightfm`) to enable the
hybrid mode.

## Running the application

```bash
python run.py
# or
streamlit run src/app.py
```

Models are trained and cached to `artifacts/` on first run; subsequent runs
reuse the cache. Delete the `.joblib` files in `artifacts/` to force retraining.

### Command-line evaluation (no Streamlit)

```bash
python scripts/run_evaluation.py --k 10 --sample-users 500 --embedding tfidf
```

Writes `artifacts/evaluation_report.csv` and uses the same corrected
evaluation protocol as the live Tab 2 UI (imports the same constants from
`evaluation.py` — see [ADR 0009](docs/adr/0009-evaluation-protocol-correction.md)).

### Tests

```bash
pytest tests/ -v
```

120 tests across 20 files. `ruff`/`mypy` are used on the `domain/`, `services/`,
`infrastructure/`, `i18n/`, and `ui/` layers plus `tests/` (not yet on the
original ML modules or `app.py`, which pre-date that discipline). Their exact
scope/rules are formalized in `pyproject.toml`, so once `requirements-dev.txt`
is installed they can be run without any extra flags:

```bash
ruff check src/skincare/domain src/skincare/services src/skincare/infrastructure src/skincare/i18n src/skincare/ui tests
mypy   # scope is defined in pyproject.toml's [tool.mypy] "files" list
```

---

## Project structure

```
skincare_ai_project/
  data/
    users.csv, products.csv, interactions.csv
  artifacts/                        # trained-model cache + logs (gitignored content)
  scripts/
    run_evaluation.py               # CLI evaluation, no Streamlit required
  src/
    app.py                          # Streamlit application (6 tabs)
    skincare/
      data.py, preprocess.py, features.py, concern.py,
      recommender.py, evaluation.py, bias.py, explainability.py, viz.py
      utils/
        io.py, logging_config.py
      domain/                       # framework-independent value objects
        profile.py, severity.py, recommendation.py, report.py
      services/                     # business logic, no Streamlit import
        severity_service.py, recommendation_service.py, report_service.py
      infrastructure/
        model_loader.py             # train-or-load + artifact caching
      ui/
        routine/                    # Routine Builder rendering
          quiz.py, severity.py, recommendations.py, report.py, components.py
      i18n/
        tr.json, en.json            # Routine Builder UI strings
  tests/                            # 20 files, 120 tests
  docs/
    adr/                            # 10 Architecture Decision Records (8 present)
  run.py
  requirements.txt
```

## Architecture Decision Records

| ADR | Summary |
|---|---|
| [0001 — Domain layer](docs/adr/0001-domain-layer.md) | Why a framework-independent `domain/` layer exists |
| [0002 — Services vs. UI](docs/adr/0002-services-vs-ui.md) | Why business logic is separated from Streamlit rendering |
| [0003 — Streamlit independence](docs/adr/0003-streamlit-independence.md) | Why `domain/`/`services/` may never import Streamlit, and how that's enforced |
| [0004 — Dataclasses for domain objects](docs/adr/0004-dataclasses-for-domain-objects.md) | Why plain frozen dataclasses were chosen over alternatives |
| [0007 — Severity reliability communication](docs/adr/0007-severity-reliability-communication.md) | Why weak-fit severity concerns are presented differently, not recalibrated |
| [0008 — Recommendation catalog strategy](docs/adr/0008-recommendation-catalog-strategy.md) | Why the current synthetic catalog remains the benchmark, and how richer data sources were evaluated |
| [0009 — Evaluation protocol correction](docs/adr/0009-evaluation-protocol-correction.md) | The audit that found the original evaluation protocol under-powered, and the fix |
| [0010 — Opt-in brand exposure cap](docs/adr/0010-opt-in-brand-exposure-cap.md) | The fairness-only brand-exposure control: what it does, why it's opt-in, and why no ranking-quality claim is made |

(ADR numbers 0005–0006 do not exist in this repository.)

## Known limitations

- **The product catalog is synthetic, 600 products, with only 5 distinct
  ingredient tokens** across the entire catalog — this caps how differentiated
  content-based recommendations and their explanations can be, independent of
  any scoring-algorithm choice.
- **The interaction dataset has a fixed structure of exactly 5 interactions
  per user.** This limits how much held-out test data any evaluation protocol
  can work with, and was found (Milestone 3.2.5) to be the primary reason
  ranking-quality comparisons between scoring approaches are not statistically
  reliable at this dataset's current scale.
- **No experiment in this project's history found a statistically reliable
  ranking-quality improvement** over the baseline content-based scorer — this
  is a documented research conclusion, not an unexamined gap.
- **The brand-exposure cap improves fairness metrics consistently and with low
  variance across seeds, while its effect on ranking quality remains
  statistically indeterminate** (not proven positive, negative, or neutral —
  see [ADR 0010](docs/adr/0010-opt-in-brand-exposure-cap.md)). It also does
  not fully recover the uncapped baseline's catalog coverage — it trades
  concentration for a narrower, though far less concentrated, effective catalog.
- **No real-world, richer product catalog (e.g. with product categories) has
  been integrated** — the current dataset has no category field at all.

## Deferred / Blocked

Explicitly researched and intentionally not pursued, each for a specific,
documented reason:

- **Open Beauty Facts integration** — license and general approach researched
  and found workable, but a real data sample could not be obtained: this
  environment's network access to the data source was blocked at acquisition
  time. No schema or integration code was written without real data to
  verify it against.
- **Sephora dataset integration** — the dataset's own license could not be
  confirmed (a permissively-licensed *scraper* for the data is not the same
  as a license for the data itself), so it was not pursued.
- **`Age` / `Hormonal_Status` as severity-model features** — investigated;
  `Age`'s relationship to one severity concern was found to be a deterministic
  artifact of how the dataset was synthetically generated rather than a
  genuine predictive signal, and `Hormonal_Status` involves sensitive
  health-adjacent categories that would need a dedicated privacy decision
  before collection — neither was implemented.
- **Budget-aware recommendation filtering** — identified as a reasonable,
  implementable feature; not built, no evidence found that made it more
  urgent than other priorities.
- **Further recommender scoring research** — after a multi-milestone
  investigation (documented across several ADRs and this repository's
  commit history) concluded that this dataset does not currently provide
  enough evidence to justify further scoring-algorithm experiments, that
  line of research was deliberately closed rather than continued speculatively.
