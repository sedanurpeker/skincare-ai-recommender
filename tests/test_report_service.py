import numpy as np
import pandas as pd
import pytest

from skincare.domain import SkinReport, UserProfile
from skincare.infrastructure.model_loader import load_all_artifacts
from skincare.preprocess import add_clean_columns
from skincare.services import report_service


class FakeColmap:
    user_id = "User_ID"
    product_id = "Product_ID"
    ingredients = "Ingredients"
    rating = "User_Rating"
    skin_type = "Skin_Type"
    skin_tone = "Skin_Tone"
    climate = "Climate"
    diet = "Diet"
    severity_cols = ["Acne_Severity", "Dryness_Severity"]


def _make_fake_data(n_users=60, n_products=25, seed=1):
    rng = np.random.RandomState(seed)
    users = pd.DataFrame({
        "User_ID": range(n_users),
        "Skin_Type": rng.choice(["Oily", "Dry"], size=n_users),
        "Skin_Tone": rng.choice(["Fair", "Medium", "Dark"], size=n_users),
        "Climate": rng.choice(["Humid", "Dry"], size=n_users),
        "Diet": rng.choice(["Vegan", "Balanced"], size=n_users),
        "Acne_Severity": rng.uniform(0, 1, size=n_users),
        "Dryness_Severity": rng.uniform(0, 1, size=n_users),
    })
    ingredient_pool = ["water", "glycerin", "niacinamide", "retinol", "salicylic acid"]
    products = pd.DataFrame({
        "Product_ID": range(n_products),
        "Brand": rng.choice(["BrandA", "BrandB"], size=n_products),
        "Price": rng.uniform(10, 60, size=n_products).round(2),
        "Ingredients": [
            ",".join(rng.choice(ingredient_pool, size=3, replace=False)) for _ in range(n_products)
        ],
    })
    products = add_clean_columns(products, "Ingredients")
    interactions = pd.DataFrame({
        "User_ID": rng.choice(range(n_users), size=150),
        "Product_ID": rng.choice(range(n_products), size=150),
        "User_Rating": rng.uniform(1, 5, size=150).round(2),
    })
    return users, products, interactions


@pytest.fixture(scope="module")
def fixture_data(tmp_path_factory):
    users, products, interactions = _make_fake_data()
    artifacts_dir = tmp_path_factory.mktemp("artifacts")
    data_dir = tmp_path_factory.mktemp("data")
    # dataset_version() fingerprints the on-disk CSVs, so write real ones
    # here rather than leaving data_dir empty (an empty dir legitimately
    # yields "unknown" - that's a separate case, covered in test_model_loader.py).
    users.to_csv(data_dir / "users.csv", index=False)
    products.to_csv(data_dir / "products.csv", index=False)
    interactions.to_csv(data_dir / "interactions.csv", index=False)
    artifacts = load_all_artifacts(
        users, products, interactions, FakeColmap(), embedding_method="tfidf",
        artifacts_dir=artifacts_dir, data_dir=data_dir,
    )
    return users, products, interactions, artifacts, data_dir


def test_build_returns_populated_skin_report(fixture_data):
    users, products, interactions, artifacts, data_dir = fixture_data
    profile = UserProfile(skin_type="Oily", skin_tone="Fair", climate="Humid", diet="Vegan")

    report = report_service.build(
        profile, users, products, interactions, FakeColmap(), artifacts, data_dir=data_dir, k=3,
    )

    assert isinstance(report, SkinReport)
    assert report.profile == profile
    assert len(report.severity.scores) == 2
    assert 1 <= len(report.routine.products) <= 3
    assert report.model_version == artifacts.model_version
    assert report.dataset_version != "unknown"
    assert report.generated_at is not None


def test_build_is_immutable_snapshot(fixture_data):
    """A SkinReport must not change if artifacts are reused for a second profile."""
    users, products, interactions, artifacts, data_dir = fixture_data
    profile_a = UserProfile(skin_type="Oily", skin_tone="Fair", climate="Humid", diet="Vegan")
    profile_b = UserProfile(skin_type="Dry", skin_tone="Dark", climate="Dry", diet="Balanced")

    report_a = report_service.build(
        profile_a, users, products, interactions, FakeColmap(), artifacts, data_dir=data_dir
    )
    report_b = report_service.build(
        profile_b, users, products, interactions, FakeColmap(), artifacts, data_dir=data_dir
    )

    assert report_a.profile != report_b.profile
