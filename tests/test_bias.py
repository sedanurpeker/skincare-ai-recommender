import numpy as np
import pandas as pd

from skincare.bias import bias_report_by_group, fairness_summary, recommendation_exposure_by_group
from skincare.concern import train_severity_regressor


class FakeColmap:
    skin_type = "Skin_Type"
    skin_tone = "Skin_Tone"
    climate = "Climate"
    diet = "Diet"
    severity_cols = ["Acne_Severity"]
    user_id = "User_ID"
    product_id = "Product_ID"


def _make_fake_users(n=300, seed=0):
    rng = np.random.RandomState(seed)
    return pd.DataFrame({
        "User_ID": range(n),
        "Skin_Type": rng.choice(["Oily", "Dry"], size=n),
        "Skin_Tone": rng.choice(["Fair", "Medium", "Dark"], size=n),
        "Climate": rng.choice(["Humid", "Dry"], size=n),
        "Diet": rng.choice(["Vegan", "Balanced"], size=n),
        "Budget_Level": rng.choice(["Low", "High"], size=n),
        "Acne_Severity": rng.uniform(0, 1, size=n),
    })


def test_bias_report_by_group_shape():
    users = _make_fake_users()
    colmap = FakeColmap()
    art, _ = train_severity_regressor(users, colmap, random_state=0)

    report = bias_report_by_group(users, colmap, art, group_col="Skin_Tone", min_n=10)
    assert not report.empty
    assert "MAE_mean" in report.columns
    assert set(report["Skin_Tone"]) <= {"Fair", "Medium", "Dark"}


def test_bias_report_by_group_missing_column_returns_empty():
    users = _make_fake_users()
    colmap = FakeColmap()
    art, _ = train_severity_regressor(users, colmap, random_state=0)

    report = bias_report_by_group(users, colmap, art, group_col="Nonexistent_Col", min_n=10)
    assert report.empty


def test_recommendation_exposure_by_group():
    users = _make_fake_users()
    products = pd.DataFrame({
        "Product_ID": [1, 2, 3, 4],
        "Brand": ["A", "B", "A", "C"],
        "Price": [10, 20, 30, 40],
    })
    colmap = FakeColmap()
    recs_by_user = {uid: [1, 2] if uid % 2 == 0 else [3, 4] for uid in users["User_ID"]}

    report = recommendation_exposure_by_group(
        recs_by_user, users, products, colmap, group_col="Budget_Level", min_n_users=5
    )
    assert not report.empty
    assert "avg_recommended_price" in report.columns


def test_fairness_summary_handles_empty():
    summary = fairness_summary(pd.DataFrame(), pd.DataFrame())
    assert isinstance(summary, str)
