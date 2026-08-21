import numpy as np
import pandas as pd
import pytest

from skincare.infrastructure.model_loader import (
    FeatureBundle,
    TrainedArtifacts,
    dataset_version,
    load_all_artifacts,
    train_or_load_concern,
    train_or_load_recommender,
)
from skincare.preprocess import add_clean_columns


class FakeColmap:
    user_id = "User_ID"
    product_id = "Product_ID"
    ingredients = "Ingredients"
    rating = "User_Rating"
    skin_type = "Skin_Type"
    skin_tone = "Skin_Tone"
    climate = "Climate"
    diet = "Diet"
    severity_cols = ["Acne_Severity"]


def _make_fake_data(n_users=40, n_products=15, seed=2):
    rng = np.random.RandomState(seed)
    users = pd.DataFrame({
        "User_ID": range(n_users),
        "Skin_Type": rng.choice(["Oily", "Dry"], size=n_users),
        "Skin_Tone": rng.choice(["Fair", "Medium"], size=n_users),
        "Climate": rng.choice(["Humid", "Dry"], size=n_users),
        "Diet": rng.choice(["Vegan", "Balanced"], size=n_users),
        "Acne_Severity": rng.uniform(0, 1, size=n_users),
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
        "User_ID": rng.choice(range(n_users), size=80),
        "Product_ID": rng.choice(range(n_products), size=80),
        "User_Rating": rng.uniform(1, 5, size=80).round(2),
    })
    return users, products, interactions


def test_train_or_load_recommender_caches_to_disk(tmp_path):
    users, products, interactions = _make_fake_data()
    bundle1, rec_art1 = train_or_load_recommender(
        users, products, interactions, FakeColmap(), "tfidf", artifacts_dir=tmp_path
    )
    assert isinstance(bundle1, FeatureBundle)
    assert (tmp_path / "recommender_tfidf.joblib").exists()
    assert (tmp_path / "features_tfidf.joblib").exists()

    bundle2, rec_art2 = train_or_load_recommender(
        users, products, interactions, FakeColmap(), "tfidf", artifacts_dir=tmp_path
    )
    assert bundle2.user_features.shape == bundle1.user_features.shape
    assert rec_art2.mode == rec_art1.mode


def test_train_or_load_concern_caches_to_disk(tmp_path):
    users, products, interactions = _make_fake_data()
    concern_art, report = train_or_load_concern(users, FakeColmap(), artifacts_dir=tmp_path)
    assert (tmp_path / "concern_regressor.joblib").exists()
    assert (tmp_path / "concern_report.joblib").exists()
    assert set(report["target"]) == {"Acne_Severity"}


def test_load_all_artifacts_returns_trained_artifacts(tmp_path):
    users, products, interactions = _make_fake_data()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    artifacts_dir = tmp_path / "artifacts"

    artifacts = load_all_artifacts(
        users, products, interactions, FakeColmap(), "tfidf",
        artifacts_dir=artifacts_dir, data_dir=data_dir,
    )
    assert isinstance(artifacts, TrainedArtifacts)
    assert artifacts.model_version
    assert artifacts.concern is not None
    assert artifacts.recommender is not None


def test_dataset_version_unknown_when_no_files(tmp_path):
    assert dataset_version(tmp_path) == "unknown"


def test_dataset_version_changes_with_file_content(tmp_path):
    (tmp_path / "users.csv").write_text("a,b\n1,2\n")
    (tmp_path / "products.csv").write_text("a,b\n1,2\n")
    (tmp_path / "interactions.csv").write_text("a,b\n1,2\n")
    v1 = dataset_version(tmp_path)

    (tmp_path / "users.csv").write_text("a,b\n1,2\n3,4\n")
    v2 = dataset_version(tmp_path)
    assert v1 != v2
