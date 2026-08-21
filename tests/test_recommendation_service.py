import numpy as np
import pandas as pd
import pytest

from skincare.domain import RoutineRecommendation, UserProfile
from skincare.infrastructure.model_loader import train_or_load_recommender
from skincare.preprocess import add_clean_columns
from skincare.services import recommendation_service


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


def _make_fake_data(n_users=60, n_products=30, seed=0):
    rng = np.random.RandomState(seed)
    users = pd.DataFrame({
        "User_ID": range(n_users),
        "Skin_Type": rng.choice(["Oily", "Dry"], size=n_users),
        "Skin_Tone": rng.choice(["Fair", "Medium", "Dark"], size=n_users),
        "Climate": rng.choice(["Humid", "Dry"], size=n_users),
        "Diet": rng.choice(["Vegan", "Balanced"], size=n_users),
        "Acne_Severity": rng.uniform(0, 1, size=n_users),
    })
    ingredient_pool = ["water", "glycerin", "niacinamide", "retinol", "salicylic acid"]
    products = pd.DataFrame({
        "Product_ID": range(n_products),
        "Brand": rng.choice(["BrandA", "BrandB", "BrandC"], size=n_products),
        "Price": rng.uniform(10, 60, size=n_products).round(2),
        "Ingredients": [
            ",".join(rng.choice(ingredient_pool, size=3, replace=False)) for _ in range(n_products)
        ],
    })
    products = add_clean_columns(products, "Ingredients")

    interactions = pd.DataFrame({
        "User_ID": rng.choice(range(n_users), size=200),
        "Product_ID": rng.choice(range(n_products), size=200),
        "User_Rating": rng.uniform(1, 5, size=200).round(2),
    })
    return users, products, interactions


@pytest.fixture(scope="module")
def fixture_data(tmp_path_factory):
    users, products, interactions = _make_fake_data()
    artifacts_dir = tmp_path_factory.mktemp("artifacts")
    bundle, rec_art = train_or_load_recommender(
        users, products, interactions, FakeColmap(), embedding_method="tfidf",
        artifacts_dir=artifacts_dir,
    )
    return users, products, interactions, bundle, rec_art


def test_recommend_routine_returns_domain_object(fixture_data):
    users, products, interactions, bundle, rec_art = fixture_data
    profile = UserProfile(skin_type="Oily", skin_tone="Fair", climate="Humid", diet="Vegan")

    result = recommendation_service.recommend_routine(
        profile, users, products, interactions, FakeColmap(), rec_art, bundle, k=5,
    )

    assert isinstance(result, RoutineRecommendation)
    assert 1 <= len(result.products) <= 5
    assert all(p.product_id in products["Product_ID"].values for p in result.products)
    assert result.reference_user_id is not None


def test_recommend_routine_includes_explanations(fixture_data):
    users, products, interactions, bundle, rec_art = fixture_data
    profile = UserProfile(skin_type="Dry", skin_tone="Dark", climate="Dry", diet="Balanced")

    result = recommendation_service.recommend_routine(
        profile, users, products, interactions, FakeColmap(), rec_art, bundle, k=3,
        with_explanations=True,
    )

    assert len(result.explanations) == len(result.products)
    explained_ids = {e.product_id for e in result.explanations}
    recommended_ids = {p.product_id for p in result.products}
    assert explained_ids == recommended_ids


def test_recommend_routine_skips_explanations_when_disabled(fixture_data):
    users, products, interactions, bundle, rec_art = fixture_data
    profile = UserProfile(skin_type="Oily", skin_tone="Fair", climate="Humid", diet="Vegan")

    result = recommendation_service.recommend_routine(
        profile, users, products, interactions, FakeColmap(), rec_art, bundle, k=3,
        with_explanations=False,
    )
    assert result.explanations == []
