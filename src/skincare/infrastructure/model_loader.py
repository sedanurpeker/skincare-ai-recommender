"""
Model/artifact loading infrastructure.

Extracted from `app.py`'s `train_or_load_models` / `train_eval_recommender`
(behavior unchanged). This module is deliberately infrastructure, not a
`service` under `services/`: it does not implement domain business rules
(severity/recommendation logic), it trains-or-loads-and-caches the artifacts
those services need (`ConcernArtifacts`, `RecommenderArtifacts`, feature
matrices). It has no Streamlit import; any UI-layer caching (e.g.
`@st.cache_resource`) should wrap these functions, not replace them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
from scipy.sparse import csr_matrix

from ..concern import ConcernArtifacts, train_severity_regressor
from ..data import ColumnMap
from ..evaluation import train_test_split_interactions
from ..features import EmbeddingMethod, build_item_features, build_user_features
from ..recommender import RecommenderArtifacts, build_recommender
from ..utils.io import dump, exists, load

logger = logging.getLogger(__name__)

#: Bumped whenever the training procedure itself changes in a way that would
#: make cached artifacts stale/incompatible. Not tied to git commit hashes so
#: it stays meaningful in `SkinReport.model_version` even after refactors.
MODEL_VERSION = "1.0.0"


@dataclass(frozen=True)
class FeatureBundle:
    """Feature matrices + encoders produced alongside a trained recommender."""

    user_features: csr_matrix
    user_feature_names: list[str]
    user_ohe: object
    user_ohe_cols: list[str]
    item_features: csr_matrix
    item_feature_names: list[str]
    tfidf_vectorizer: Optional[object]
    item_embedding_dense: Optional[object]
    interactions_mat: csr_matrix


@dataclass(frozen=True)
class TrainedArtifacts:
    """Everything a service needs to serve predictions/recommendations."""

    bundle: FeatureBundle
    recommender: RecommenderArtifacts
    concern: ConcernArtifacts
    concern_report: pd.DataFrame
    model_version: str = MODEL_VERSION


def dataset_version(data_dir: str | Path) -> str:
    """Best-effort dataset fingerprint for `SkinReport.dataset_version`.

    Uses the combined size + modification time of the three CSVs rather than
    hashing their contents, so it stays cheap to compute on every report
    build while still changing whenever the data on disk changes.
    """
    data_dir = Path(data_dir)
    parts = []
    for name in ("users.csv", "products.csv", "interactions.csv"):
        f = data_dir / name
        if f.exists():
            stat = f.stat()
            parts.append(f"{name}:{stat.st_size}:{int(stat.st_mtime)}")
    return "|".join(parts) if parts else "unknown"


def train_or_load_recommender(
    users: pd.DataFrame,
    products: pd.DataFrame,
    interactions: pd.DataFrame,
    colmap: ColumnMap,
    embedding_method: EmbeddingMethod,
    artifacts_dir: str | Path,
) -> tuple[FeatureBundle, RecommenderArtifacts]:
    """Train the recommender + feature pipeline, or load it from cache.

    Direct extraction of `app.py`'s former `train_or_load_models` (recommender
    half only; severity half is `train_or_load_concern` below, split for
    single-responsibility since they cache independently).
    """
    artifacts_dir = Path(artifacts_dir)
    key = embedding_method
    rec_path = artifacts_dir / f"recommender_{key}.joblib"
    feat_path = artifacts_dir / f"features_{key}.joblib"

    if exists(rec_path) and exists(feat_path):
        bundle_dict = load(feat_path)
        rec_art = load(rec_path)
        return FeatureBundle(**bundle_dict), rec_art

    user_feat, user_feat_names, user_ohe, user_ohe_cols = build_user_features(users, colmap)
    item_feat, item_feat_names, tfidf_vec, item_dense = build_item_features(
        products, "ingredients_clean", method=embedding_method
    )

    rec_art, inter_mat = build_recommender(
        users=users,
        products=products,
        interactions=interactions,
        colmap=colmap,
        user_features=user_feat,
        user_feature_names=user_feat_names,
        item_features=item_feat,
        item_feature_names=item_feat_names,
        no_components=64,
        loss="warp",
    )

    bundle = FeatureBundle(
        user_features=user_feat,
        user_feature_names=user_feat_names,
        user_ohe=user_ohe,
        user_ohe_cols=user_ohe_cols,
        item_features=item_feat,
        item_feature_names=item_feat_names,
        tfidf_vectorizer=tfidf_vec,
        item_embedding_dense=item_dense,
        interactions_mat=inter_mat,
    )
    logger.info("Yeni model eğitildi (embedding=%s, mode=%s).", embedding_method, rec_art.mode)
    dump(bundle.__dict__, feat_path)
    dump(rec_art, rec_path)
    return bundle, rec_art


def train_or_load_concern(
    users: pd.DataFrame,
    colmap: ColumnMap,
    artifacts_dir: str | Path,
) -> tuple[ConcernArtifacts, pd.DataFrame]:
    """Train the severity regressor, or load it from cache.

    Direct extraction of `app.py`'s former `train_or_load_models` (severity
    half).
    """
    artifacts_dir = Path(artifacts_dir)
    concern_path = artifacts_dir / "concern_regressor.joblib"
    report_path = artifacts_dir / "concern_report.joblib"

    if exists(concern_path) and exists(report_path):
        return load(concern_path), load(report_path)

    concern_art, concern_report = train_severity_regressor(users, colmap)
    logger.info("Yeni severity regresyon modeli eğitildi.")
    dump(concern_art, concern_path)
    dump(concern_report, report_path)
    return concern_art, concern_report


def load_all_artifacts(
    users: pd.DataFrame,
    products: pd.DataFrame,
    interactions: pd.DataFrame,
    colmap: ColumnMap,
    embedding_method: EmbeddingMethod,
    artifacts_dir: str | Path,
    data_dir: str | Path,
) -> TrainedArtifacts:
    """Train-or-load everything needed to serve predictions/recommendations.

    Single entry point used by `app.py` (wrapped in `@st.cache_resource`) and
    intended to be the same entry point a future FastAPI startup hook calls.
    """
    bundle, rec_art = train_or_load_recommender(
        users, products, interactions, colmap, embedding_method, artifacts_dir
    )
    concern_art, concern_report = train_or_load_concern(users, colmap, artifacts_dir)
    return TrainedArtifacts(
        bundle=bundle,
        recommender=rec_art,
        concern=concern_art,
        concern_report=concern_report,
    )


def train_eval_recommender(
    users: pd.DataFrame,
    products: pd.DataFrame,
    interactions: pd.DataFrame,
    colmap: ColumnMap,
    embedding_method: EmbeddingMethod,
    test_size: float,
    min_interactions: int,
    random_state: int,
) -> tuple[RecommenderArtifacts, csr_matrix, csr_matrix, csr_matrix, pd.DataFrame]:
    """Train a recommender on a train/test split, for evaluation only.

    Direct extraction of `app.py`'s former `train_eval_recommender`
    (unchanged behavior). Not cached to disk - this is deliberately re-run
    per evaluation request, matching prior behavior.
    """
    train_df, test_df = train_test_split_interactions(
        interactions, colmap, test_size=test_size,
        min_interactions_per_user=min_interactions, random_state=random_state,
    )
    user_feat, user_feat_names, _, _ = build_user_features(users, colmap)
    item_feat, item_feat_names, _, _ = build_item_features(products, "ingredients_clean", method=embedding_method)

    rec_art, train_mat = build_recommender(
        users=users, products=products, interactions=train_df, colmap=colmap,
        user_features=user_feat, user_feature_names=user_feat_names,
        item_features=item_feat, item_feature_names=item_feat_names,
        no_components=64, loss="warp", epochs=15,
    )
    return rec_art, train_mat, user_feat, item_feat, test_df
