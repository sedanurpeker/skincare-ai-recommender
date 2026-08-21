from __future__ import annotations

"""
Öneri sistemi değerlendirme modülü.

Neden gerekli?
    Bir öneri sisteminin "iyi" olduğunu iddia edebilmek için onu ölçmek gerekir.
    Bu modül:
      1) Kullanıcı bazlı train/test ayrımı yapar (data leakage'i önlemek için
         her kullanıcının etkileşimlerinin bir kısmını test'e ayırır).
      2) Precision@K, Recall@K, NDCG@K, MAP@K gibi standart ranking metriklerini hesaplar.
      3) Rastgele (random) ve popülerlik (most-popular) baseline'lar ile karşılaştırma yapar.
      4) Coverage (kataloğun ne kadarı önerilebiliyor) ve intra-list diversity hesaplar.

Tüm fonksiyonlar saf numpy/pandas ile yazılmıştır; LightFM'e bağımlı değildir,
bu yüzden `recommender.py`'deki hem "lightfm" hem "content" modlarıyla çalışır.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# 1) Train / Test split (kullanıcı bazlı, leave-N-out)
# ---------------------------------------------------------------------------

def train_test_split_interactions(
    interactions: pd.DataFrame,
    colmap,
    test_size: float = 0.2,
    min_interactions_per_user: int = 5,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Her kullanıcının etkileşimlerinden bir kısmını test'e ayırır (leave-N-out).
    Az etkileşimi olan kullanıcılar (min_interactions_per_user altı) tamamen
    train'de bırakılır; aksi halde bu kullanıcılar için hem eğitim sinyali
    hem de anlamlı bir test seti kalmaz.

    Returns
    -------
    train_df, test_df
    """
    rng = np.random.RandomState(random_state)
    ucol = colmap.user_id

    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for uid, grp in interactions.groupby(ucol):
        n = len(grp)
        if n < min_interactions_per_user:
            train_parts.append(grp)
            continue

        n_test = max(1, int(round(n * test_size)))
        idx = grp.index.to_numpy().copy()
        rng.shuffle(idx)
        test_idx = idx[:n_test]
        train_idx = idx[n_test:]

        test_parts.append(grp.loc[test_idx])
        train_parts.append(grp.loc[train_idx])

    train_df = pd.concat(train_parts, axis=0).reset_index(drop=True) if train_parts else interactions.iloc[0:0]
    test_df = pd.concat(test_parts, axis=0).reset_index(drop=True) if test_parts else interactions.iloc[0:0]
    return train_df, test_df


# ---------------------------------------------------------------------------
# 2) Ranking metrikleri (tek kullanıcı için)
# ---------------------------------------------------------------------------

def precision_at_k(recommended: Sequence[int], relevant: set, k: int) -> float:
    if k <= 0:
        return 0.0
    top_k = recommended[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for i in top_k if i in relevant)
    return hits / len(top_k)


def recall_at_k(recommended: Sequence[int], relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for i in top_k if i in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: Sequence[int], relevant: set, k: int) -> float:
    top_k = recommended[:k]
    dcg = 0.0
    for rank, item in enumerate(top_k, start=1):
        if item in relevant:
            dcg += 1.0 / np.log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / np.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision_at_k(recommended: Sequence[int], relevant: set, k: int) -> float:
    top_k = recommended[:k]
    if not relevant:
        return 0.0
    hits = 0
    score = 0.0
    for rank, item in enumerate(top_k, start=1):
        if item in relevant:
            hits += 1
            score += hits / rank
    denom = min(len(relevant), k)
    return score / denom if denom > 0 else 0.0


# ---------------------------------------------------------------------------
# 3) Baseline öneri üreticiler
# ---------------------------------------------------------------------------

def popularity_ranking(train_interactions_mat: csr_matrix) -> np.ndarray:
    """En popüler item indekslerini (azalan sırada) döndürür."""
    pop = np.asarray(train_interactions_mat.sum(axis=0)).ravel()
    order = np.argsort(-pop)
    return order


def random_recommend(n_items: int, k: int, rng: np.random.RandomState) -> np.ndarray:
    return rng.choice(n_items, size=min(k, n_items), replace=False)


# ---------------------------------------------------------------------------
# 4) Coverage & Diversity
# ---------------------------------------------------------------------------

def catalog_coverage(all_recommended_item_indices: List[Sequence[int]], n_items: int) -> float:
    """Önerilen (tekrar sayılmayan) benzersiz item oranı."""
    if n_items == 0:
        return 0.0
    seen = set()
    for lst in all_recommended_item_indices:
        seen.update(lst)
    return len(seen) / n_items


def intra_list_diversity(recommended_item_indices: Sequence[int], item_features: csr_matrix) -> float:
    """
    Bir öneri listesinin içindeki ürünlerin birbirine ne kadar BENZEMEDİĞİ (1 - ortalama cosine similarity).
    Yüksek değer = daha çeşitli öneriler.
    """
    if len(recommended_item_indices) < 2:
        return 0.0
    sub = item_features[list(recommended_item_indices)]
    sim = cosine_similarity(sub)
    n = sim.shape[0]
    off_diag_sum = sim.sum() - np.trace(sim)
    n_pairs = n * (n - 1)
    if n_pairs == 0:
        return 0.0
    avg_sim = off_diag_sum / n_pairs
    return float(1.0 - avg_sim)


# ---------------------------------------------------------------------------
# 5) Ana değerlendirme döngüsü
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    method: str
    k: int
    precision: float
    recall: float
    ndcg: float
    map_score: float
    coverage: float
    diversity: float
    n_users_evaluated: int


def _relevant_items_for_user(test_df: pd.DataFrame, colmap, uid: int, item_id_map: Dict[int, int],
                              rating_threshold: Optional[float] = None) -> set:
    ucol, icol, rcol = colmap.user_id, colmap.product_id, colmap.rating
    sub = test_df[test_df[ucol].astype(int) == uid]
    if rcol and rcol in sub.columns and rating_threshold is not None:
        sub = sub[sub[rcol].astype(float) >= rating_threshold]
    ids = sub[icol].astype(int).tolist()
    return {item_id_map[i] for i in ids if i in item_id_map}


def evaluate_recommender(
    score_fn: Callable[[int], np.ndarray],
    users_to_eval: Sequence[int],
    user_id_map: Dict[int, int],
    item_id_map: Dict[int, int],
    train_interactions_mat: csr_matrix,
    test_df: pd.DataFrame,
    colmap,
    item_features: Optional[csr_matrix] = None,
    k: int = 10,
    method_name: str = "model",
    rating_threshold: Optional[float] = None,
) -> EvalResult:
    """
    Genel amaçlı değerlendirme fonksiyonu.

    score_fn(user_internal_idx) -> tüm itemlar için skor dizisi (n_items,)
        Bu fonksiyon "recommend_for_existing_user" mantığını sarmalayan bir closure olmalı;
        böylece evaluate_recommender hem LightFM hem content-based hem de baseline'lar için
        aynı şekilde kullanılabilir.
    """
    n_items = train_interactions_mat.shape[1]
    precisions, recalls, ndcgs, maps, diversities = [], [], [], [], []
    all_recs: List[Sequence[int]] = []
    n_eval = 0

    for uid in users_to_eval:
        if uid not in user_id_map:
            continue
        uidx = user_id_map[uid]
        relevant = _relevant_items_for_user(test_df, colmap, uid, item_id_map, rating_threshold)
        if not relevant:
            continue

        scores = np.asarray(score_fn(uidx), dtype=np.float64).copy()

        # train'de görülenleri öneriden çıkar (leakage'i önlemek + gerçekçilik için)
        seen = train_interactions_mat[uidx].indices
        if len(seen):
            scores[seen] = -np.inf

        top_k = np.argsort(-scores)[:k]
        top_k = [int(i) for i in top_k]

        precisions.append(precision_at_k(top_k, relevant, k))
        recalls.append(recall_at_k(top_k, relevant, k))
        ndcgs.append(ndcg_at_k(top_k, relevant, k))
        maps.append(average_precision_at_k(top_k, relevant, k))
        if item_features is not None:
            diversities.append(intra_list_diversity(top_k, item_features))
        all_recs.append(top_k)
        n_eval += 1

    coverage = catalog_coverage(all_recs, n_items) if all_recs else 0.0

    return EvalResult(
        method=method_name,
        k=k,
        precision=float(np.mean(precisions)) if precisions else 0.0,
        recall=float(np.mean(recalls)) if recalls else 0.0,
        ndcg=float(np.mean(ndcgs)) if ndcgs else 0.0,
        map_score=float(np.mean(maps)) if maps else 0.0,
        coverage=float(coverage),
        diversity=float(np.mean(diversities)) if diversities else 0.0,
        n_users_evaluated=n_eval,
    )


def results_to_dataframe(results: List[EvalResult]) -> pd.DataFrame:
    rows = [
        {
            "method": r.method,
            "k": r.k,
            "Precision@K": r.precision,
            "Recall@K": r.recall,
            "NDCG@K": r.ndcg,
            "MAP@K": r.map_score,
            "Coverage": r.coverage,
            "Diversity": r.diversity,
            "n_users": r.n_users_evaluated,
        }
        for r in results
    ]
    return pd.DataFrame(rows).sort_values("NDCG@K", ascending=False).reset_index(drop=True)
