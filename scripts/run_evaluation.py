"""
Offline değerlendirme script'i.

Streamlit'i açmadan, komut satırından öneri sisteminin Precision@K / Recall@K /
NDCG@K / MAP@K / Coverage / Diversity metriklerini hesaplar; model, popülerlik
ve rastgele baseline'ları karşılaştırır; sonucu artifacts/evaluation_report.csv
olarak kaydeder. Bitirme projesi raporunda doğrudan kullanılabilecek bir tablo üretir.

Kullanım:
    python scripts/run_evaluation.py --k 10 --sample-users 500 --embedding tfidf
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.append(str(SRC))

import numpy as np
import pandas as pd

from skincare.data import load_data
from skincare.preprocess import add_clean_columns
from skincare.features import build_user_features, build_item_features
from skincare.recommender import build_recommender, make_score_fn, has_lightfm
from skincare.evaluation import (
    DEFAULT_POSITIVE_RATING_THRESHOLD,
    RECOMMENDED_EVAL_TEST_SIZE,
    train_test_split_interactions,
    evaluate_recommender,
    popularity_ranking,
    results_to_dataframe,
    EvalResult,
)
from skincare.utils.logging_config import setup_logging

DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"


def main():
    parser = argparse.ArgumentParser(description="Öneri sistemi offline değerlendirme")
    parser.add_argument("--k", type=int, default=10, help="Top-K")
    parser.add_argument("--sample-users", type=int, default=500, help="Değerlendirilecek kullanıcı sayısı (hız için örneklenir)")
    parser.add_argument("--embedding", type=str, default="tfidf", choices=["tfidf", "word2vec", "sbert"])
    parser.add_argument("--test-size", type=float, default=RECOMMENDED_EVAL_TEST_SIZE)
    parser.add_argument("--min-interactions", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    logger = setup_logging(ART_DIR)
    logger.info("Veri yükleniyor...")
    users, products, interactions, colmap = load_data(DATA_DIR)
    products = add_clean_columns(products, colmap.ingredients)

    logger.info("Train/test ayrımı yapılıyor (kullanıcı bazlı leave-N-out)...")
    train_df, test_df = train_test_split_interactions(
        interactions, colmap, test_size=args.test_size,
        min_interactions_per_user=args.min_interactions, random_state=args.random_state,
    )
    logger.info(f"Train: {len(train_df)} satır | Test: {len(test_df)} satır")

    logger.info("Feature'lar oluşturuluyor...")
    user_feat, user_feat_names, user_ohe, user_ohe_cols = build_user_features(users, colmap)
    item_feat, item_feat_names, tfidf_vec, item_dense = build_item_features(
        products, "ingredients_clean", method=args.embedding
    )

    logger.info(f"Model eğitiliyor (LightFM mevcut mu: {has_lightfm()})...")
    rec_art, train_inter_mat = build_recommender(
        users=users, products=products, interactions=train_df, colmap=colmap,
        user_features=user_feat, user_feature_names=user_feat_names,
        item_features=item_feat, item_feature_names=item_feat_names,
        no_components=64, loss="warp", epochs=15,
    )

    rng = np.random.RandomState(args.random_state)
    all_user_ids = users[colmap.user_id].astype(int).unique()
    sample_ids = rng.choice(all_user_ids, size=min(args.sample_users, len(all_user_ids)), replace=False).tolist()

    results = []

    # --- Model
    logger.info(f"Model ({rec_art.mode}) değerlendiriliyor...")
    score_fn = make_score_fn(rec_art, user_feat, item_feat, train_inter_mat)
    results.append(evaluate_recommender(
        score_fn, sample_ids, rec_art.user_id_map, rec_art.item_id_map,
        train_inter_mat, test_df, colmap, item_features=item_feat,
        k=args.k, method_name=f"model_{rec_art.mode}_{args.embedding}",
        rating_threshold=DEFAULT_POSITIVE_RATING_THRESHOLD,
    ))

    # --- Popularity baseline
    logger.info("Popülerlik baseline değerlendiriliyor...")
    pop_order = popularity_ranking(train_inter_mat)
    n_items = train_inter_mat.shape[1]
    pop_scores = np.zeros(n_items, dtype=np.float32)
    pop_scores[pop_order] = np.arange(n_items, 0, -1)

    def pop_score_fn(_uidx):
        return pop_scores

    results.append(evaluate_recommender(
        pop_score_fn, sample_ids, rec_art.user_id_map, rec_art.item_id_map,
        train_inter_mat, test_df, colmap, item_features=item_feat,
        k=args.k, method_name="baseline_popularity",
        rating_threshold=DEFAULT_POSITIVE_RATING_THRESHOLD,
    ))

    # --- Random baseline
    logger.info("Rastgele baseline değerlendiriliyor...")
    rng2 = np.random.RandomState(args.random_state + 1)

    def random_score_fn(_uidx):
        return rng2.rand(n_items)

    results.append(evaluate_recommender(
        random_score_fn, sample_ids, rec_art.user_id_map, rec_art.item_id_map,
        train_inter_mat, test_df, colmap, item_features=item_feat,
        k=args.k, method_name="baseline_random",
        rating_threshold=DEFAULT_POSITIVE_RATING_THRESHOLD,
    ))

    report = results_to_dataframe(results)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ART_DIR / "evaluation_report.csv"
    report.to_csv(out_path, index=False)

    logger.info(f"Rapor kaydedildi: {out_path}")
    print("\n=== Değerlendirme Sonuçları ===")
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
