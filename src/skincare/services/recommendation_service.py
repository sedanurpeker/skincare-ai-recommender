"""
Recommendation service.

Wraps `recommender.cold_start_recommend` and
`explainability.explain_recommendation_by_ingredient_overlap` (both
unchanged) behind a single call that takes/returns domain objects instead of
tuples/dicts. No Streamlit import - see docs/adr/0002-services-vs-ui.md.
"""

from __future__ import annotations

import pandas as pd

from ..domain import RecommendationExplanation, RecommendedProduct, RoutineRecommendation, UserProfile
from ..explainability import explain_recommendation_by_ingredient_overlap, top_rated_items_for_user
from ..infrastructure.model_loader import FeatureBundle
from ..recommender import RecommenderArtifacts, cold_start_recommend


def recommend_routine(
    profile: UserProfile,
    users: pd.DataFrame,
    products: pd.DataFrame,
    interactions: pd.DataFrame,
    colmap,
    recommender_artifacts: RecommenderArtifacts,
    bundle: FeatureBundle,
    k: int = 5,
    with_explanations: bool = True,
) -> RoutineRecommendation:
    """Build a cold-start routine recommendation for a profile.

    Parameters
    ----------
    bundle : the `FeatureBundle` from
        `infrastructure.model_loader.train_or_load_recommender`, supplying
        the OHE/feature matrices `cold_start_recommend` needs.
    k : number of products to recommend (kept small by default - this
        service backs the productized "Routine Builder" experience, not the
        raw top-10 list in the existing "Öneriler" tab).
    """
    raw_profile = profile.to_feature_dict(colmap)
    reference_user_id, similarity, raw_recs = cold_start_recommend(
        users=users,
        colmap=colmap,
        art=recommender_artifacts,
        new_user_profile=raw_profile,
        user_ohe=bundle.user_ohe,
        user_ohe_cols=bundle.user_ohe_cols,
        user_features=bundle.user_features,
        item_features=bundle.item_features,
        interactions_mat=bundle.interactions_mat,
        k=k,
    )

    price_map = _price_map(products, colmap)
    brand_map = _brand_map(products, colmap)
    recommended_products = [
        RecommendedProduct(
            product_id=pid,
            score=score,
            brand=brand_map.get(pid),
            price=price_map.get(pid),
        )
        for pid, score in raw_recs
    ]

    explanations: list[RecommendationExplanation] = []
    if with_explanations:
        reference_product_ids = top_rated_items_for_user(interactions, colmap, reference_user_id)
        for pid, _ in raw_recs:
            overlap = explain_recommendation_by_ingredient_overlap(
                products, colmap, recommended_product_id=pid,
                reference_product_ids=reference_product_ids,
            )
            explanations.append(
                RecommendationExplanation(
                    product_id=pid,
                    shared_ingredient_keys=overlap["shared_ingredients"],
                    shared_count=overlap["shared_count"],
                )
            )

    return RoutineRecommendation(
        products=recommended_products,
        explanations=explanations,
        reference_user_id=reference_user_id,
        similarity=similarity,
    )


def _price_map(products: pd.DataFrame, colmap) -> dict[int, float]:
    if "Price" not in products.columns:
        return {}
    return dict(zip(products[colmap.product_id].astype(int), products["Price"].astype(float)))


def _brand_map(products: pd.DataFrame, colmap) -> dict[int, str]:
    if "Brand" not in products.columns:
        return {}
    return dict(zip(products[colmap.product_id].astype(int), products["Brand"].astype(str)))
