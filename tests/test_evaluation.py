import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from skincare.evaluation import (
    DEFAULT_POSITIVE_RATING_THRESHOLD,
    RECOMMENDED_EVAL_TEST_SIZE,
    _relevant_items_for_user,
    average_precision_at_k,
    catalog_coverage,
    evaluate_recommender,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    train_test_split_interactions,
)


def test_precision_recall_perfect_hit():
    recommended = [1, 2, 3, 4, 5]
    relevant = {1, 2, 3}
    assert precision_at_k(recommended, relevant, k=3) == 1.0
    assert recall_at_k(recommended, relevant, k=3) == 1.0


def test_precision_recall_no_hit():
    recommended = [10, 11, 12]
    relevant = {1, 2, 3}
    assert precision_at_k(recommended, relevant, k=3) == 0.0
    assert recall_at_k(recommended, relevant, k=3) == 0.0


def test_precision_partial_hit():
    recommended = [1, 99, 2, 99, 99]
    relevant = {1, 2}
    # top-5: 1 hit + 1 hit out of 5 -> precision = 2/5
    assert precision_at_k(recommended, relevant, k=5) == 0.4
    assert recall_at_k(recommended, relevant, k=5) == 1.0


def test_ndcg_order_matters():
    relevant = {1}
    # relevant item at rank 1 -> perfect ndcg
    assert ndcg_at_k([1, 2, 3], relevant, k=3) == 1.0
    # relevant item at rank 3 -> lower than perfect but > 0
    score_late = ndcg_at_k([2, 3, 1], relevant, k=3)
    assert 0 < score_late < 1.0


def test_average_precision():
    recommended = [1, 2, 3, 4]
    relevant = {1, 3}
    # hits at rank 1 (1/1) and rank 3 (2/3) -> avg = (1 + 2/3) / 2
    expected = (1.0 + (2 / 3)) / 2
    assert abs(average_precision_at_k(recommended, relevant, k=4) - expected) < 1e-9


def test_catalog_coverage():
    recs = [[1, 2], [2, 3], [4]]
    cov = catalog_coverage(recs, n_items=10)
    assert cov == 4 / 10


def test_train_test_split_keeps_low_activity_users_in_train():
    class FakeColmap:
        user_id = "User_ID"

    df = pd.DataFrame({
        "User_ID": [1, 1, 1, 1, 1, 1, 2, 2],  # user 1: 6 etkileşim, user 2: 2 etkileşim
        "Product_ID": range(8),
    })
    train, test = train_test_split_interactions(
        df, FakeColmap(), test_size=0.3, min_interactions_per_user=5, random_state=0
    )
    # user 2 (az etkileşim) tamamen train'de olmalı
    assert (test["User_ID"] == 2).sum() == 0
    assert (train["User_ID"] == 2).sum() == 2
    # user 1 hem train hem test'te temsil edilmeli
    assert (train["User_ID"] == 1).sum() + (test["User_ID"] == 1).sum() == 6
    assert (test["User_ID"] == 1).sum() >= 1


# ---------------------------------------------------------------------------
# Milestone 3.2.1: positive-rating relevance threshold
# ---------------------------------------------------------------------------

class _FakeColmapRating:
    user_id = "User_ID"
    product_id = "Product_ID"
    rating = "User_Rating"


def test_default_positive_rating_threshold_is_3_0():
    """Locks in the empirically-justified value from the Milestone 3.2.1
    audit (docs/adr/0009) so an accidental future edit is caught by tests."""
    assert DEFAULT_POSITIVE_RATING_THRESHOLD == 3.0


def test_recommended_eval_test_size_is_0_4():
    assert RECOMMENDED_EVAL_TEST_SIZE == 0.4


def test_relevant_items_ratings_below_threshold_excluded():
    test_df = pd.DataFrame({
        "User_ID": [1, 1, 1],
        "Product_ID": [10, 11, 12],
        "User_Rating": [1.5, 2.9, 2.99],  # all below 3.0
    })
    item_id_map = {10: 0, 11: 1, 12: 2}
    relevant = _relevant_items_for_user(
        test_df, _FakeColmapRating(), uid=1, item_id_map=item_id_map,
        rating_threshold=DEFAULT_POSITIVE_RATING_THRESHOLD,
    )
    assert relevant == set()


def test_relevant_items_ratings_at_or_above_threshold_included():
    test_df = pd.DataFrame({
        "User_ID": [1, 1, 1, 1],
        "Product_ID": [10, 11, 12, 13],
        "User_Rating": [3.0, 3.5, 4.9, 2.99],  # first three at/above, last below
    })
    item_id_map = {10: 0, 11: 1, 12: 2, 13: 3}
    relevant = _relevant_items_for_user(
        test_df, _FakeColmapRating(), uid=1, item_id_map=item_id_map,
        rating_threshold=DEFAULT_POSITIVE_RATING_THRESHOLD,
    )
    assert relevant == {0, 1, 2}
    assert 3 not in relevant


def test_relevant_items_threshold_none_preserves_existing_behavior():
    """rating_threshold=None (the unchanged default) must keep including
    EVERY test interaction as relevant, regardless of rating value -
    exactly the pre-Milestone-3.2.1 behavior, not silently changed."""
    test_df = pd.DataFrame({
        "User_ID": [1, 1],
        "Product_ID": [10, 11],
        "User_Rating": [1.0, 5.0],  # one very low, one very high
    })
    item_id_map = {10: 0, 11: 1}
    relevant = _relevant_items_for_user(
        test_df, _FakeColmapRating(), uid=1, item_id_map=item_id_map,
        rating_threshold=None,
    )
    assert relevant == {0, 1}  # both included, low rating not excluded


def test_evaluate_recommender_default_rating_threshold_is_none():
    """evaluate_recommender's own default must remain unchanged - callers
    that don't pass rating_threshold get the pre-3.2.1 behavior."""
    import inspect

    sig = inspect.signature(evaluate_recommender)
    assert sig.parameters["rating_threshold"].default is None


def test_train_test_split_at_recommended_test_size_produces_expected_structure():
    """test_size=RECOMMENDED_EVAL_TEST_SIZE (0.4) on a 5-interactions/user
    dataset should yield ~2 test / ~3 train per user, not the old ~1/~4
    split - confirms the documented split math without needing the full
    15,000-user dataset."""
    df = pd.DataFrame({
        "User_ID": [1] * 5 + [2] * 5,
        "Product_ID": list(range(10)),
    })

    class FakeColmap:
        user_id = "User_ID"

    train, test = train_test_split_interactions(
        df, FakeColmap(), test_size=RECOMMENDED_EVAL_TEST_SIZE,
        min_interactions_per_user=5, random_state=0,
    )
    assert (test["User_ID"] == 1).sum() == 2
    assert (train["User_ID"] == 1).sum() == 3
    assert (test["User_ID"] == 2).sum() == 2
    assert (train["User_ID"] == 2).sum() == 3
    # no leakage: train/test must not share any (User_ID, Product_ID) pair.
    # (Both dataframes are reset_index(drop=True) internally, so comparing
    # raw .index values would be meaningless - compare the actual pairs.)
    train_pairs = set(zip(train["User_ID"], train["Product_ID"]))
    test_pairs = set(zip(test["User_ID"], test["Product_ID"]))
    assert train_pairs.isdisjoint(test_pairs)


def test_evaluate_recommender_zero_relevant_users_excluded_not_scored_as_failure():
    """A user with a non-empty test set but zero POSITIVE (post-threshold)
    items must be excluded from the aggregated metrics entirely (not
    scored as a 0.0), and the exclusion must be visible via
    n_users_zero_relevant rather than silently absorbed."""
    # 2 users: user 1 has one relevant item, user 2's only test item is
    # below threshold (unratable as "success" under this protocol).
    test_df = pd.DataFrame({
        "User_ID": [1, 2],
        "Product_ID": [100, 101],
        "User_Rating": [5.0, 1.0],
    })
    train_mat = csr_matrix((2, 2))  # 2 users x 2 items, no train history
    user_id_map = {1: 0, 2: 1}
    item_id_map = {100: 0, 101: 1}

    def score_fn(_uidx):
        return np.array([1.0, 0.5])

    result = evaluate_recommender(
        score_fn, users_to_eval=[1, 2], user_id_map=user_id_map, item_id_map=item_id_map,
        train_interactions_mat=train_mat, test_df=test_df, colmap=_FakeColmapRating(),
        k=10, rating_threshold=DEFAULT_POSITIVE_RATING_THRESHOLD,
    )
    assert result.n_users_evaluated == 1  # only user 1 counted
    assert result.n_users_zero_relevant == 1  # user 2 tracked, not silently dropped
    # user 2's exclusion must not drag the average toward a spurious 0.0 -
    # the aggregated precision reflects only user 1's actual outcome.
    # (precision denominator is len(top_k)=2, the tiny 2-item catalog here,
    # not k=10 - top_k can't exceed the number of items available.)
    assert result.precision == 0.5
