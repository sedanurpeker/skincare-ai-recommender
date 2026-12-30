import numpy as np
import pandas as pd

from skincare.concern import predict_severity, train_severity_regressor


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


def test_train_severity_regressor_returns_report():
    users = _make_fake_users()
    art, report = train_severity_regressor(users, FakeColmap(), random_state=0)

    assert set(report["target"]) == {"Acne_Severity", "Dryness_Severity"}
    assert (report["MAE"] >= 0).all()
    assert art.feature_cols == ["Skin_Type", "Skin_Tone", "Climate", "Diet"]


def test_predict_severity_returns_all_targets():
    users = _make_fake_users()
    art, _ = train_severity_regressor(users, FakeColmap(), random_state=0)

    profile = {"Skin_Type": "Oily", "Skin_Tone": "Fair", "Climate": "Humid", "Diet": "Vegan"}
    pred = predict_severity(art, profile)

    assert set(pred.keys()) == {"Acne_Severity", "Dryness_Severity"}
    for v in pred.values():
        assert isinstance(v, float)


def test_predict_severity_handles_unseen_category():
    """OHE handle_unknown='ignore' sayesinde hiç görülmemiş kategori çökmemeli."""
    users = _make_fake_users()
    art, _ = train_severity_regressor(users, FakeColmap(), random_state=0)

    profile = {"Skin_Type": "NeverSeenBefore", "Skin_Tone": "Fair", "Climate": "Humid", "Diet": "Vegan"}
    pred = predict_severity(art, profile)
    assert set(pred.keys()) == {"Acne_Severity", "Dryness_Severity"}
