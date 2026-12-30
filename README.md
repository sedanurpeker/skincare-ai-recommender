# Skincare AI Recommender

[![CI](https://github.com/sedanurpeker/skincare-ai-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/sedanurpeker/skincare-ai-recommender/actions/workflows/ci.yml)

A Streamlit app that recommends skincare products, estimates the severity of five skin concerns and shows how reliable each estimate is. The app interface is in Turkish.

**[Live demo](https://skincare-ai-recommender.streamlit.app/)** (it may take a moment to wake up)

![Routine builder with severity estimates](docs/screenshot.png)

## Features

- Content-based recommendations using TF-IDF over product ingredients
- Severity estimates for acne, dryness, pigmentation, aging and sensitivity
- SHAP explanations, hidden when an estimate is unreliable
- Recommendation metrics compared with random and popularity baselines
- Error and exposure analysis across user groups

## Results

The data is synthetic: 15,000 users, 600 products and 75,000 interactions.

**Severity estimation**

| Concern | MAE | R² |
|---|---|---|
| Dryness | 0.23 | 0.980 |
| Sensitivity | 0.16 | 0.977 |
| Pigmentation | 0.30 | 0.940 |
| Acne | 1.27 | 0.759 |
| Aging | 1.12 | -0.039 |

The aging model is worse than predicting the average, so the app marks it as unreliable instead of hiding the problem.

**Recommendations (K = 10)**

| Method | NDCG | MAP | Coverage |
|---|---|---|---|
| Content-based | 0.0086 | 0.0056 | 95.8% |
| Popularity | 0.0088 | 0.0053 | 2.0% |
| Random | 0.0077 | 0.0045 | 100% |

The recommender does not clearly outperform the baselines. The catalogue has only five distinct ingredient tokens, which limits what a content-based model can learn.

## Architecture

- **`domain`**: typed objects without framework dependencies
- **`services`**: recommendation, severity and report logic
- **`infrastructure`**: model training, loading and caching
- **`ui`**: Streamlit components

Tests check that `domain` and `services` do not depend on Streamlit. Design decisions are recorded in [docs/adr](docs/adr).

## Tech stack

Python, scikit-learn, pandas, SHAP, Streamlit, pytest, Ruff, mypy, GitHub Actions

## Run locally

Requires Python 3.11 or later. The commands are for Windows Command Prompt.

```bash
git clone https://github.com/sedanurpeker/skincare-ai-recommender.git
cd skincare-ai-recommender
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

The models are trained on the first run and cached in `artifacts/`.

## Tests and evaluation

```bash
pip install -r requirements-dev.txt
python -m pytest
python scripts/run_evaluation.py --k 10 --sample-users 500 --embedding tfidf
```

## Limitations

- Results on synthetic data do not show how the system would perform for real users.
- Each user has only five interactions, which makes ranking metrics noisy.
- The output is not medical advice or a diagnosis.
