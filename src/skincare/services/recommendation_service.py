"""
Recommendation service.

Wraps `recommender.cold_start_recommend` and
`explainability.explain_recommendation_by_ingredient_overlap` (both
unchanged) behind a single call that takes/returns domain objects instead of
tuples/dicts. No Streamlit import - see docs/adr/0002-services-vs-ui.md.

Milestone 3.3 adds an optional, opt-in `brand_exposure_cap` parameter - a
fairness/exposure post-processing step, not a ranking-quality feature. See
docs/adr/0010-opt-in-brand-exposure-cap.md.
"""

from __future__ import annotations

import pandas as pd

from ..domain import RecommendationExplanation, RecommendedProduct, RoutineRecommendation, UserProfile
from ..explainability import explain_recommendation_by_ingredient_overlap, top_rated_items_for_user
from ..infrastructure.model_loader import FeatureBundle
from ..recommender import RecommenderArtifacts, apply_brand_exposure_cap, cold_start_recommend

#: Candidate pool size requested from cold_start_recommend when
#: brand_exposure_cap=True, so the cap has enough of the same ranking to
#: select from. Chosen to comfortably exceed any k used in this UI today
#: (k defaults to 5); not exposed as a parameter since it's an
#: implementation detail of the cap, not a user-facing choice.
_CAP_CANDIDATE_POOL_SIZE = 60

#: Matches the value validated in Milestones 3.2.3-3.2.6's research.
_DEFAULT_BRAND_EXPOSURE_FRACTION = 0.3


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
    brand_exposure_cap: bool = False,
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
    brand_exposure_cap : optional, Milestone 3.3, default False. When
        False (default), behavior is unchanged from before this parameter
        existed. When True, requests a larger candidate pool from
        `cold_start_recommend` (via its own optional `n_candidates`,
        itself unchanged score-wise) and applies
        `recommender.apply_brand_exposure_cap` before building the final
        product/explanation lists - a fairness/exposure control, not a
        ranking-quality claim. See
        docs/adr/0010-opt-in-brand-exposure-cap.md.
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
        n_candidates=_CAP_CANDIDATE_POOL_SIZE if brand_exposure_cap else None,
    )

    brand_map = _brand_map(products, colmap)
    price_map = _price_map(products, colmap)

    if brand_exposure_cap:
        final_recs = apply_brand_exposure_cap(
            raw_recs, brand_map, k=k, max_brand_fraction=_DEFAULT_BRAND_EXPOSURE_FRACTION
        )
    else:
        final_recs = raw_recs

    recommended_products = [
        RecommendedProduct(
            product_id=pid,
            score=score,
            brand=brand_map.get(pid),
            price=price_map.get(pid),
        )
        for pid, score in final_recs
    ]

    explanations: list[RecommendationExplanation] = []
    if with_explanations:
        reference_product_ids = top_rated_items_for_user(interactions, colmap, reference_user_id)
        for pid, _ in final_recs:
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
