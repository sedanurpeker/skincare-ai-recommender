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
