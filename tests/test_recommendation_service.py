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


# ---------------------------------------------------------------------------
# Milestone 3.3: brand_exposure_cap (opt-in, default disabled)
# ---------------------------------------------------------------------------

def test_brand_exposure_cap_default_is_false():
    import inspect
    sig = inspect.signature(recommendation_service.recommend_routine)
    assert sig.parameters["brand_exposure_cap"].default is False


def test_brand_exposure_cap_disabled_matches_pre_milestone_behavior(fixture_data):
    """F. brand_exposure_cap=False (and the unset default) must produce
    the exact same RoutineRecommendation as calling cold_start_recommend
    directly at k with no n_candidates - proving the service's default
    path is unchanged by this milestone's addition."""
    from skincare.recommender import cold_start_recommend

    users, products, interactions, bundle, rec_art = fixture_data
    profile = UserProfile(skin_type="Oily", skin_tone="Fair", climate="Humid", diet="Vegan")

    result_implicit = recommendation_service.recommend_routine(
        profile, users, products, interactions, FakeColmap(), rec_art, bundle, k=5,
    )
    result_explicit_false = recommendation_service.recommend_routine(
        profile, users, products, interactions, FakeColmap(), rec_art, bundle, k=5,
        brand_exposure_cap=False,
    )
    assert [(p.product_id, p.score) for p in result_implicit.products] == \
           [(p.product_id, p.score) for p in result_explicit_false.products]

    raw_profile = profile.to_feature_dict(FakeColmap())
    _, _, raw_recs = cold_start_recommend(
        users=users, colmap=FakeColmap(), art=rec_art, new_user_profile=raw_profile,
        user_ohe=bundle.user_ohe, user_ohe_cols=bundle.user_ohe_cols,
        user_features=bundle.user_features, item_features=bundle.item_features,
        interactions_mat=bundle.interactions_mat, k=5,
    )
    assert [(p.product_id, p.score) for p in result_implicit.products] == raw_recs


def test_brand_exposure_cap_enabled_respects_cap_with_backfill_awareness(fixture_data):
    """The fixture catalog has 3 brands, so at k=10/cap=30% (max 3/brand),
    3*3=9 < 10 - backfill means at most one brand may exceed the nominal
    cap, by the minimum needed to reach k."""
    from collections import Counter

    users, products, interactions, bundle, rec_art = fixture_data
    profile = UserProfile(skin_type="Dry", skin_tone="Dark", climate="Dry", diet="Balanced")

    result = recommendation_service.recommend_routine(
        profile, users, products, interactions, FakeColmap(), rec_art, bundle, k=10,
        brand_exposure_cap=True,
    )
    assert len(result.products) == 10
    counts = Counter(p.brand for p in result.products)
    cap_count = max(1, int(10 * 0.3))
    over_cap = [c for c in counts.values() if c > cap_count]
    assert len(over_cap) <= 1


def test_brand_exposure_cap_enabled_explanations_stay_aligned_with_products(fixture_data):
    """G. explanations must remain aligned with the FINAL (capped/
    reordered) product list, not the original uncapped ranking."""
    users, products, interactions, bundle, rec_art = fixture_data
    profile = UserProfile(skin_type="Oily", skin_tone="Fair", climate="Humid", diet="Vegan")

    result = recommendation_service.recommend_routine(
        profile, users, products, interactions, FakeColmap(), rec_art, bundle, k=6,
        brand_exposure_cap=True, with_explanations=True,
    )
    assert [e.product_id for e in result.explanations] == [p.product_id for p in result.products]


def test_brand_exposure_cap_enabled_no_duplicate_products(fixture_data):
    users, products, interactions, bundle, rec_art = fixture_data
    profile = UserProfile(skin_type="Oily", skin_tone="Fair", climate="Humid", diet="Vegan")

    result = recommendation_service.recommend_routine(
        profile, users, products, interactions, FakeColmap(), rec_art, bundle, k=8,
        brand_exposure_cap=True,
    )
    pids = [p.product_id for p in result.products]
    assert len(pids) == len(set(pids))
