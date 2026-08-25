# AI-Powered Personalized Skincare Recommendation & Analysis

A Streamlit application for personalized skincare recommendations, skin-concern severity estimation, explainable recommendations, and fairness analysis.

The project combines machine learning with layered software architecture, automated testing, documented evaluation, and an explicit research process that distinguishes implemented features from experimental and deferred work.

## Tech Stack

**Python · Streamlit · scikit-learn · pandas · NumPy · pytest · Ruff · mypy**

---

## Why this project?

This is not only a recommendation model.

The project focuses on three things together:

- **Recommendation** — finding skincare products relevant to a user's profile and interaction history.
- **Explainability** — communicating why products are recommended and how reliable severity estimates are.
- **Engineering & research discipline** — testing assumptions, correcting the evaluation protocol when necessary, documenting architectural decisions, and explicitly avoiding unsupported performance claims.

> **Research note:** No proven ranking-quality improvement is claimed for the recommender. The available dataset does not provide enough statistical power to reliably distinguish scoring approaches across random seeds.

---

## Contents

- [Problem Statement](#problem-statement)
- [Key Features](#key-features)
- [What This Project Does NOT Claim](#what-this-project-does-not-claim)
- [Architecture](#architecture)
- [Data / ML Pipeline](#data--ml-pipeline)
- [Recommendation System](#recommendation-system)
- [Evaluation Methodology](#evaluation-methodology-current-live-protocol)
- [Fairness / Exposure Analysis](#fairness--exposure-analysis)
- [Routine Builder](#routine-builder)
- [Setup](#setup)
- [Running the Application](#running-the-application)
- [Project Structure](#project-structure)
- [Tests](#tests)
- [Architecture Decision Records](#architecture-decision-records)
- [Known Limitations](#known-limitations)
- [Deferred / Blocked](#deferred--blocked)

---

## Problem Statement

Given a user's skin profile (skin type, skin tone, climate, diet), the system:

1. Estimates severity for five skin concerns — **Acne, Dryness, Pigmentation, Aging, and Sensitivity** — using a regression model and communicates how reliable each individual estimate actually is rather than presenting all five with equal confidence.

2. Recommends skincare products with a plain-language explanation based on shared ingredients with products the user, or a similar reference user, liked.

3. Evaluates recommendation quality against random and popularity baselines using a documented and corrected evaluation protocol rather than simply training and shipping without measurement.

The engineering emphasis is as much on **honest measurement and documented decision-making** as on the model code itself. Several milestones exist specifically to audit, correct, or deliberately reject earlier assumptions.

---

## Key Features

- **6-tab Streamlit application**
  - Recommendations
  - Live evaluation
  - Embedding visualization
  - Fairness / bias reporting
  - About page
  - Guided Routine Builder

- **Content-based recommendation**
  - TF-IDF over product ingredients
  - Optional LightFM hybrid mode when LightFM is installed
  - Shared evaluation and explanation infrastructure

- **Severity estimation with reliability communication**
  - Regression model for five skin concerns
  - Weakly supported concerns are explicitly distinguished from better-supported estimates

- **Explainability**
  - SHAP-based severity explanations when SHAP is installed
  - Ingredient-overlap explanations for recommendations

- **Corrected evaluation protocol**
  - Precision@K
  - Recall@K
  - NDCG@K
  - MAP@K
  - Random and popularity baselines
  - Audited relevance threshold and test split

- **Two fairness analyses**
  - Severity-prediction error balance across demographic groups
  - Recommendation-exposure balance across groups

- **Opt-in brand-exposure fairness control**
  - Deterministic 30% per-brand exposure cap
  - Implemented and unit-tested
  - Disabled by default
  - Not invoked by the live application
  - Evaluated strictly as a fairness intervention, not a ranking-quality improvement

- **Routine Builder**
  - Guided 4-question quiz
  - Severity estimation
  - 3–5 product recommendations
  - Plain-language explanations
  - Visible non-diagnostic disclaimer

- **Layered architecture**
  - `domain`
  - `services`
  - `infrastructure`
  - `ui`
  - Architecture-boundary tests enforce framework independence

- **Quality engineering**
  - 120 automated tests
  - Ruff static analysis
  - mypy static type checking
  - Architecture boundary tests
  - 18-commit linear development history
  - 8 Architecture Decision Records

---

## What This Project Does NOT Claim

To keep this README consistent with the project's research findings:

- **No proven ranking-quality improvement is claimed** for the recommender.

  The dataset contains very few positive interactions per user, which does not currently provide enough statistical power to reliably distinguish scoring approaches across random seeds.

- **The brand-exposure cap does not claim to improve NDCG/MAP.**

  It is a fairness/exposure control only. Its ranking-quality effect remains statistically indeterminate at the current dataset scale.

- **This is not a commercially production-ready system.**

  It is a portfolio/research project using a synthetic 600-product catalog, with no payment, inventory, or real-user infrastructure.

- **No Open Beauty Facts or Sephora integration exists.**

  Both were researched as potential future sources but were not integrated.

---

## Architecture

```text
Streamlit UI (src/app.py)
   │
   ├── Tab 1 (raw recommendations)
   │      └── recommender.py directly
   │          (pre-dates the layered refactor)
   │
   └── Tab 6 (Routine Builder)
          │
          ▼
      ui/routine/*.py
          │
          ▼
      services/
      ├── severity_service
      ├── recommendation_service
      └── report_service
          │
          ├───────────────┐
          ▼               ▼
      domain/        infrastructure/
          │               │
          │               └── model_loader
          │                   train-or-load + caching
          │
          ▼
      Original ML modules
      ├── concern.py
      ├── recommender.py
      ├── features.py
      ├── preprocess.py
      ├── evaluation.py
      ├── bias.py
      └── explainability.py
          │
          ▼
      data/*.csv
```

The `domain/` and `services/` layers have zero Streamlit dependency. This is enforced by `tests/test_architecture_boundaries.py`.

Tab 1 still calls `recommender.py` directly because it predates the layered refactor. This asymmetry is documented rather than hidden.

---

## Data / ML Pipeline

- **`data.py`**
  - Loads and auto-detects dataset column names.

- **`preprocess.py`**
  - Cleans and tokenizes product ingredients.

- **`features.py`**
  - Builds user features from skin type, skin tone, climate, and diet.
  - Builds TF-IDF item representations.
  - Optional Word2Vec / SBERT paths when their dependencies are installed.

- **`concern.py`**
  - Trains a `MultiOutputRegressor` for five skin-concern severity estimates.

- **`recommender.py`**
  - Uses LightFM when available.
  - Otherwise uses content-based cosine similarity.
  - Supports existing-user and cold-start recommendation.
  - Contains the opt-in brand-exposure cap.

- **`evaluation.py`**
  - Precision@K
  - Recall@K
  - NDCG@K
  - MAP@K
  - Coverage
  - Diversity
  - Random and popularity baselines

- **`bias.py`**
  - Measures severity-error balance.
  - Measures recommendation-exposure balance.

- **`explainability.py`**
  - SHAP severity explanations.
  - Ingredient-overlap recommendation explanations.

---

## Recommendation System

### Content-based mode

Content-based recommendation is the active default unless LightFM is separately installed.

The model represents product ingredients using TF-IDF and calculates similarity between products and user preference profiles.

### Existing-user path

For users already present in the interaction dataset, recommendations are based on products associated with their previous positive interactions.

### Cold-start path

For a new profile, the system identifies similar users and builds a recommendation profile from their interaction history.

The Routine Builder also uses this path through:

```text
services.recommendation_service
        ↓
recommender.cold_start_recommend
```

### Brand-exposure cap

The project also contains an opt-in fairness control:

```text
recommender.apply_brand_exposure_cap
```

It applies a deterministic post-score reranking step that limits any single brand to **30% of the recommendation list**.

The control is:

- implemented
- unit-tested
- deterministic
- disabled by default
- not currently invoked by the live application

Its purpose is to reduce brand concentration.

Research showed a consistent fairness/exposure effect across tested random seeds, while the effect on NDCG/MAP remains **statistically indeterminate** at the current dataset scale.

---

## Evaluation Methodology (Current Live Protocol)

The current evaluation protocol is used by both the Streamlit evaluation interface and the CLI evaluation script.

### Test split

**40% of each user's interactions are held out for testing.**

The split is user-based leave-N-out. Users with too few interactions remain entirely in training.

### Relevance threshold

A rating of:

```text
>= 3.0
```

is treated as a positive/relevant interaction for ranking metrics.

### Users with no relevant test items

Users with zero positive interactions in their held-out test set are excluded from ranking metrics.

The excluded count is explicitly reported as:

```text
n_users_zero_relevant
```

This avoids silently treating users without relevant test items as recommendation failures.

### Metrics

The evaluation reports:

- Precision@K
- Recall@K
- NDCG@K
- MAP@K
- Coverage
- Diversity

Results are compared against:

- Random baseline
- Popularity baseline

The protocol itself was audited during development. The original 20% split/no-threshold protocol was found to be under-powered and was replaced with the current corrected methodology.

See:

[ADR 0009 — Evaluation Protocol Correction](docs/adr/0009-evaluation-protocol-correction.md)

---

## Fairness / Exposure Analysis

The project intentionally treats recommendation quality and fairness as separate measurements.

### 1. Severity-error balance

The severity model is evaluated across demographic groups using prediction error such as MAE.

Groups include factors such as:

- Skin tone
- Budget level
- Diet
- Climate

### 2. Recommendation-exposure balance

The recommendation system is analyzed for differences in:

- Price
- Brand diversity
- Product uniqueness

These measurements are reported separately because strong performance in one dimension does not imply strong performance in another.

---

## Routine Builder

The Routine Builder is a guided 4-question flow based on:

- Skin type
- Skin tone
- Climate
- Diet

The answers are passed through the same underlying services used by the rest of the application.

The generated report contains:

1. Severity estimates for five concerns
2. Reliability communication for weakly supported estimates
3. 3–5 recommended products
4. Plain-language explanations
5. A permanent disclaimer stating that the output is an AI estimate, not a medical diagnosis

The flow is implemented through:

```text
ui/routine/
    quiz.py
    severity.py
    recommendations.py
    report.py
    components.py
```

and composed through:

```text
services/report_service.py
```

---

## Setup

### 1. Create a virtual environment

```bash
python3 -m venv .venv
```

Windows:

```powershell
.venv\Scripts ctivate
```

### 2. Install application dependencies

```bash
pip install -r requirements.txt
```

### 3. Install development dependencies

Optional, but required for running the project's test and quality checks:

```bash
pip install -r requirements-dev.txt
```

LightFM is intentionally not included in the default requirements because it can be difficult to build on some Windows/Python configurations.

The application automatically falls back to content-based recommendation when LightFM is unavailable.

---

## Running the Application

```bash
python run.py
```

or:

```bash
streamlit run src/app.py
```

Models are trained and cached in:

```text
artifacts/
```

on first run.

Delete the generated `.joblib` files from `artifacts/` to force model retraining.

---

## Command-Line Evaluation

The evaluation can also be run without Streamlit:

```bash
python scripts/run_evaluation.py --k 10 --sample-users 500 --embedding tfidf
```

The script writes:

```text
artifacts/evaluation_report.csv
```

and uses the same corrected evaluation protocol as the live Streamlit evaluation interface.

---

## Tests

Run the full test suite:

```bash
pytest tests/ -v
```

Current repository status:

```text
120 tests
20 test files
```

The newer architectural layers are also checked with Ruff and mypy.

### Ruff

```bash
ruff check src/skincare/domain src/skincare/services src/skincare/infrastructure src/skincare/i18n src/skincare/ui tests
```

### mypy

```bash
mypy
```

The mypy scope is defined in `pyproject.toml`.

---

## Project Structure

```text
skincare-ai-recommender/
│
├── data/
│   ├── users.csv
│   ├── products.csv
│   └── interactions.csv
│
├── artifacts/
│   └── .gitkeep
│
├── docs/
│   └── adr/
│       ├── 0001-domain-layer.md
│       ├── 0002-services-vs-ui.md
│       ├── 0003-streamlit-independence.md
│       ├── 0004-dataclasses-for-domain-objects.md
│       ├── 0007-severity-reliability-communication.md
│       ├── 0008-recommendation-catalog-strategy.md
│       ├── 0009-evaluation-protocol-correction.md
│       └── 0010-opt-in-brand-exposure-cap.md
│
├── scripts/
│   └── run_evaluation.py
│
├── src/
│   ├── app.py
│   └── skincare/
│       ├── data.py
│       ├── preprocess.py
│       ├── features.py
│       ├── concern.py
│       ├── recommender.py
│       ├── evaluation.py
│       ├── bias.py
│       ├── explainability.py
│       ├── viz.py
│       │
│       ├── domain/
│       ├── services/
│       ├── infrastructure/
│       ├── ui/
│       │   └── routine/
│       ├── i18n/
│       └── utils/
│
├── tests/
│
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── run.py
└── README.md
```

---

## Architecture Decision Records

The project documents major engineering decisions through ADRs.

| ADR | Decision |
|---|---|
| [0001 — Domain layer](docs/adr/0001-domain-layer.md) | Introduces a framework-independent domain layer |
| [0002 — Services vs. UI](docs/adr/0002-services-vs-ui.md) | Separates business logic from Streamlit rendering |
| [0003 — Streamlit independence](docs/adr/0003-streamlit-independence.md) | Enforces framework independence of domain/services |
| [0004 — Dataclasses for domain objects](docs/adr/0004-dataclasses-for-domain-objects.md) | Uses frozen dataclasses for domain objects |
| [0007 — Severity reliability communication](docs/adr/0007-severity-reliability-communication.md) | Communicates weak model reliability explicitly |
| [0008 — Recommendation catalog strategy](docs/adr/0008-recommendation-catalog-strategy.md) | Documents the catalog/data-source strategy |
| [0009 — Evaluation protocol correction](docs/adr/0009-evaluation-protocol-correction.md) | Records the evaluation audit and corrected protocol |
| [0010 — Opt-in brand exposure cap](docs/adr/0010-opt-in-brand-exposure-cap.md) | Documents the fairness-only brand exposure intervention |

> ADRs 0005 and 0006 are intentionally absent from the current repository.

---

## Known Limitations

- **Synthetic product catalog:** 600 products with only 5 distinct ingredient tokens across the catalog. This limits how differentiated content-based recommendations can become.

- **Fixed interaction structure:** each user has exactly 5 interactions. This limits the amount of held-out test data available for evaluation.

- **No statistically reliable ranking-quality improvement was demonstrated** over the baseline content-based scorer.

- **Brand-exposure cap:** consistently reduces brand concentration and improves fairness/exposure metrics across tested seeds, while its ranking-quality effect remains statistically indeterminate — not proven positive, negative, or neutral.

- **No richer real-world catalog:** the current dataset has no product category field and no integrated real-world product catalog.

---

## Deferred / Blocked

The following areas were investigated but intentionally not implemented:

### Open Beauty Facts

A potential integration was researched, but the environment's network access prevented obtaining a real data sample. No integration code was written without data to validate against.

### Sephora

A potential dataset was investigated, but its own data license could not be confidently confirmed. A permissively licensed scraper does not automatically imply that the underlying dataset itself is permissively licensed.

### Age / Hormonal Status

Age showed evidence of being a synthetic artifact in the dataset rather than a genuine predictive signal.

Hormonal status involves sensitive health-adjacent categories and would require a dedicated privacy decision before collection.

Neither was implemented.

### Budget-aware recommendations

Identified as a reasonable future capability, but there was no evidence that made it more urgent than the project's existing priorities.

### Further recommender scoring research

A multi-milestone investigation concluded that the current dataset does not provide enough evidence to justify further scoring-algorithm experiments.

The research direction was deliberately closed rather than continued speculatively.

---

## Project Status

**Functionally complete and portfolio-ready.**

The project intentionally distinguishes between:

- **Implemented and tested capabilities**
- **Research findings**
- **Experimental capabilities**
- **Deferred or blocked work**

The goal is not to claim that every experiment succeeded.

The goal is to demonstrate a complete engineering process:

```text
Build
  ↓
Measure
  ↓
Audit
  ↓
Find weaknesses
  ↓
Correct methodology
  ↓
Test again
  ↓
Document the decision
```

The repository's commit history and ADRs provide the detailed development trail behind this process.
