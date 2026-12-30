import sys

import numpy as np
import pandas as pd
import pytest

from skincare.concern import train_severity_regressor
from skincare.domain import SeverityPrediction, UserProfile
from skincare.services import severity_service


class FakeColmap:
    skin_type = "Skin_Type"
    skin_tone = "Skin_Tone"
    climate = "Climate"
    diet = "Diet"
    severity_cols = ["Acne_Severity", "Dryness_Severity"]


def _make_fake_users(n=200, seed=0):
    rng = np.random.RandomState(seed)
    return pd.DataFrame({
        "User_ID": range(n),
        "Skin_Type": rng.choice(["Oily", "Dry", "Combination"], size=n),
        "Skin_Tone": rng.choice(["Fair", "Medium", "Dark"], size=n),
        "Climate": rng.choice(["Humid", "Dry", "Temperate"], size=n),
        "Diet": rng.choice(["Vegan", "Balanced", "Keto"], size=n),
        "Acne_Severity": rng.uniform(0, 1, size=n),
        "Dryness_Severity": rng.uniform(0, 1, size=n),
    })


@pytest.fixture(scope="module")
def concern_artifacts():
    users = _make_fake_users()
    art, _ = train_severity_regressor(users, FakeColmap(), random_state=0)
    return art


def test_predict_returns_severity_prediction(concern_artifacts):
    profile = UserProfile(skin_type="Oily", skin_tone="Fair", climate="Humid", diet="Vegan")
    result = severity_service.predict(profile, FakeColmap(), concern_artifacts, with_explanation=False)

    assert isinstance(result, SeverityPrediction)
    assert {s.concern_key for s in result.scores} == {"Acne_Severity", "Dryness_Severity"}
    assert result.explanations == []


def test_predict_without_shap_degrades_gracefully(concern_artifacts, monkeypatch):
    """When SHAP cannot be imported, explanations must stay empty, not raise."""
    monkeypatch.setitem(sys.modules, "shap", None)
    profile = UserProfile(skin_type="Oily", skin_tone="Fair", climate="Humid", diet="Vegan")
    result = severity_service.predict(profile, FakeColmap(), concern_artifacts, with_explanation=True)

    assert isinstance(result, SeverityPrediction)
    assert result.explanations == []  # graceful degradation, not an exception


def test_predict_with_shap_returns_explanations(concern_artifacts):
    pytest.importorskip("shap")
    profile = UserProfile(skin_type="Oily", skin_tone="Fair", climate="Humid", diet="Vegan")
    result = severity_service.predict(profile, FakeColmap(), concern_artifacts, with_explanation=True)

    assert {e.concern_key for e in result.explanations} == {"Acne_Severity", "Dryness_Severity"}
    selected = {"Skin_Type_Oily", "Skin_Tone_Fair", "Climate_Humid", "Diet_Vegan"}
    for explanation in result.explanations:
        assert explanation.top_contributions
        assert {c.feature_key for c in explanation.top_contributions} <= selected


def test_predict_handles_unseen_category(concern_artifacts):
    """OHE handle_unknown='ignore' must still hold through the service boundary."""
    profile = UserProfile(skin_type="NeverSeenBefore", skin_tone="Fair", climate="Humid", diet="Vegan")
    result = severity_service.predict(profile, FakeColmap(), concern_artifacts, with_explanation=False)
    assert len(result.scores) == 2
