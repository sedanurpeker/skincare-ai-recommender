import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from skincare.evaluation import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    average_precision_at_k,
    catalog_coverage,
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
