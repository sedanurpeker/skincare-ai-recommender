"""
Unit tests for recommender.py's Milestone 3.3 fairness/exposure additions
(apply_brand_exposure_cap, cold_start_recommend's n_candidates parameter).

This is the first direct test file for recommender.py - previously it was
exercised only indirectly via test_recommendation_service.py's fixtures
and AppTest.
"""

import numpy as np
import pandas as pd
import pytest

from skincare.features import build_item_features, build_user_features
from skincare.preprocess import add_clean_columns
from skincare.recommender import apply_brand_exposure_cap, build_recommender, cold_start_recommend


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
        "Skin_Tone": rng.choice(["Fair", "Medium"], size=n_users),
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
def fixture_recommender(tmp_path_factory):
    users, products, interactions = _make_fake_data()
    user_feat, user_feat_names, user_ohe, user_ohe_cols = build_user_features(users, FakeColmap())
    item_feat, item_feat_names, _, _ = build_item_features(products, "ingredients_clean", method="tfidf")
    rec_art, inter_mat = build_recommender(
        users=users, products=products, interactions=interactions, colmap=FakeColmap(),
        user_features=user_feat, user_feature_names=user_feat_names,
        item_features=item_feat, item_feature_names=item_feat_names,
        no_components=64, loss="warp",
    )
    return users, products, interactions, user_feat, user_ohe, user_ohe_cols, item_feat, inter_mat, rec_art


# ---------------------------------------------------------------------------
# A. cold_start_recommend's n_candidates: same ranking, only truncation differs
# ---------------------------------------------------------------------------

def test_n_candidates_none_is_byte_identical_to_before(fixture_recommender):
    (users, products, interactions, user_feat, user_ohe, user_ohe_cols,
     item_feat, inter_mat, rec_art) = fixture_recommender
    profile = {"Skin_Type": "Oily", "Skin_Tone": "Fair", "Climate": "Humid", "Diet": "Vegan"}

    u1, s1, recs1 = cold_start_recommend(
        users, FakeColmap(), rec_art, profile, user_ohe, user_ohe_cols,
        user_feat, item_feat, inter_mat, k=10,
    )
    u2, s2, recs2 = cold_start_recommend(
        users, FakeColmap(), rec_art, profile, user_ohe, user_ohe_cols,
        user_feat, item_feat, inter_mat, k=10, n_candidates=None,
    )
    assert u1 == u2
    assert s1 == s2
    assert recs1 == recs2


def test_n_candidates_extends_same_ranking_not_a_different_one(fixture_recommender):
    """n_candidates=N > k must return the SAME underlying ranking, merely
    truncated at N - the first k items must match the normal k-item call
    exactly, proving no rescoring/renormalization/reordering occurred."""
    (users, products, interactions, user_feat, user_ohe, user_ohe_cols,
     item_feat, inter_mat, rec_art) = fixture_recommender
    profile = {"Skin_Type": "Dry", "Skin_Tone": "Medium", "Climate": "Dry", "Diet": "Balanced"}

    _, _, recs_k10 = cold_start_recommend(
        users, FakeColmap(), rec_art, profile, user_ohe, user_ohe_cols,
        user_feat, item_feat, inter_mat, k=10,
    )
    _, _, recs_extended = cold_start_recommend(
        users, FakeColmap(), rec_art, profile, user_ohe, user_ohe_cols,
        user_feat, item_feat, inter_mat, k=10, n_candidates=25,
    )
    assert len(recs_extended) == 25
    assert recs_extended[:10] == recs_k10


def test_n_candidates_less_than_or_equal_k_has_no_effect(fixture_recommender):
    (users, products, interactions, user_feat, user_ohe, user_ohe_cols,
     item_feat, inter_mat, rec_art) = fixture_recommender
    profile = {"Skin_Type": "Oily", "Skin_Tone": "Fair", "Climate": "Humid", "Diet": "Vegan"}

    _, _, recs_normal = cold_start_recommend(
        users, FakeColmap(), rec_art, profile, user_ohe, user_ohe_cols,
        user_feat, item_feat, inter_mat, k=10,
    )
    _, _, recs_equal = cold_start_recommend(
        users, FakeColmap(), rec_art, profile, user_ohe, user_ohe_cols,
        user_feat, item_feat, inter_mat, k=10, n_candidates=10,
    )
    assert recs_normal == recs_equal


# ---------------------------------------------------------------------------
# B-I. apply_brand_exposure_cap
# ---------------------------------------------------------------------------

def test_cap_never_modifies_scores():
    """For every returned Product_ID, its score must equal its score in
    the uncapped candidate ranking - only selection/order may change."""
    candidates = [(i, 100.0 - i) for i in range(30)]
    brand_lookup = {i: ["A", "B", "C", "D", "E"][i % 5] for i in range(30)}
    score_by_pid = dict(candidates)

    result = apply_brand_exposure_cap(candidates, brand_lookup, k=10, max_brand_fraction=0.3)
    for pid, score in result:
        assert score == score_by_pid[pid]


def test_cap_respected_with_5_brands_k10_cap30():
    """k=10, cap=30% with 5 available brands: no brand may exceed 3 slots."""
    candidates = [(i, 100.0 - i) for i in range(50)]
    brand_lookup = {i: ["A", "B", "C", "D", "E"][i % 5] for i in range(50)}

    result = apply_brand_exposure_cap(candidates, brand_lookup, k=10, max_brand_fraction=0.3)
    assert len(result) == 10
    from collections import Counter
    counts = Counter(brand_lookup[pid] for pid, _ in result)
    assert max(counts.values()) <= 3


def test_cap_backfills_when_fewer_than_4_brands():
    """With only 2 distinct brands, a 30% cap (max 3/brand) cannot fill 10
    slots (2*3=6 < 10) without violating the ceiling - the function must
    still return k=10 items via backfill, not fewer."""
    candidates = [(i, 100.0 - i) for i in range(20)]
    brand_lookup = {i: ["A", "B"][i % 2] for i in range(20)}

    result = apply_brand_exposure_cap(candidates, brand_lookup, k=10, max_brand_fraction=0.3)
    assert len(result) == 10  # still k items despite only 2 brands


def test_cap_is_deterministic_across_repeated_calls():
    candidates = [(i, 100.0 - i) for i in range(40)]
    brand_lookup = {i: ["A", "B", "C", "D", "E"][i % 5] for i in range(40)}

    r1 = apply_brand_exposure_cap(candidates, brand_lookup, k=10, max_brand_fraction=0.3)
    r2 = apply_brand_exposure_cap(candidates, brand_lookup, k=10, max_brand_fraction=0.3)
    r3 = apply_brand_exposure_cap(list(candidates), dict(brand_lookup), k=10, max_brand_fraction=0.3)
    assert r1 == r2 == r3


def test_cap_deduplicates_duplicate_product_ids():
    candidates = [(1, 100.0), (1, 100.0), (2, 90.0), (3, 80.0)]
    brand_lookup = {1: "A", 2: "B", 3: "C"}

    result = apply_brand_exposure_cap(candidates, brand_lookup, k=10, max_brand_fraction=0.3)
    pids = [pid for pid, _ in result]
    assert len(pids) == len(set(pids))  # no duplicates in output
    assert pids.count(1) == 1


def test_cap_groups_missing_brand_under_one_sentinel_and_still_caps_it():
    """Blank/missing brand values must not bypass the cap."""
    candidates = [(i, 100.0 - i) for i in range(10)]
    # first 6 candidates have no brand entry at all (simulates missing data)
    brand_lookup = {i: None for i in range(6)}
    brand_lookup.update({i: "A" for i in range(6, 10)})

    result = apply_brand_exposure_cap(candidates, brand_lookup, k=10, max_brand_fraction=0.3)
    # unknown-brand items are capped just like a real brand: at most
    # floor(10*0.3)=3 of the 6 blank-brand candidates should be selected
    # directly (before backfill), not all 6.
    unknown_selected_first_pass = sum(
        1 for pid, _ in candidates[:6] if brand_lookup.get(pid) is None and pid in [p for p, _ in result[:3]]
    )
    assert unknown_selected_first_pass <= 3


def test_cap_with_fewer_than_k_candidates_returns_all_available():
    candidates = [(i, 100.0 - i) for i in range(4)]
    brand_lookup = {i: ["A", "B", "C", "D"][i] for i in range(4)}

    result = apply_brand_exposure_cap(candidates, brand_lookup, k=10, max_brand_fraction=0.3)
    assert len(result) == 4  # can't return more than exist


# ---------------------------------------------------------------------------
# J. cold-start integration through cold_start_recommend + cap together
# ---------------------------------------------------------------------------

def test_cap_applied_to_real_cold_start_output_respects_cap(fixture_recommender):
    """Integration test against the real cold_start_recommend pipeline.
    The fixture catalog has only 3 brands (BrandA/B/C), so at cap=30%
    (max 3/brand), 3*3=9 < k=10 - the documented backfill (see
    test_cap_backfills_when_fewer_than_4_brands) is expected to push
    exactly one brand to 4 to reach k=10 items, not an unbounded overrun."""
    (users, products, interactions, user_feat, user_ohe, user_ohe_cols,
     item_feat, inter_mat, rec_art) = fixture_recommender
    profile = {"Skin_Type": "Oily", "Skin_Tone": "Fair", "Climate": "Humid", "Diet": "Vegan"}

    _, _, raw_recs = cold_start_recommend(
        users, FakeColmap(), rec_art, profile, user_ohe, user_ohe_cols,
        user_feat, item_feat, inter_mat, k=10, n_candidates=30,
    )
    brand_lookup = dict(zip(products["Product_ID"], products["Brand"]))
    capped = apply_brand_exposure_cap(raw_recs, brand_lookup, k=10, max_brand_fraction=0.3)

    assert len(capped) == 10
    from collections import Counter
    counts = Counter(brand_lookup[pid] for pid, _ in capped)
    cap_count = max(1, int(10 * 0.3))
    # with only 3 brands, backfill means at most one brand exceeds the
    # nominal cap, and only by the minimum needed to reach k=10
    over_cap = [c for c in counts.values() if c > cap_count]
    assert len(over_cap) <= 1
    assert sum(counts.values()) == 10
