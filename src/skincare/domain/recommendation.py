"""
Recommendation domain objects.

Wrap the output of `recommender.cold_start_recommend` /
`recommender.recommend_for_existing_user` and
`explainability.explain_recommendation_by_ingredient_overlap` into typed,
immutable objects, keyed by product id rather than positional tuples.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RecommendedProduct:
    """A single recommended product with its model score and display facts."""

    product_id: int
    score: float
    brand: str | None = None
    price: float | None = None


@dataclass(frozen=True)
class RecommendationExplanation:
    """Why a given product was recommended (ingredient-overlap based).

    `shared_ingredient_keys` are raw ingredient tokens (see
    `preprocess.tokenize_ingredients`), not display sentences - same
    translation-agnostic convention as `severity.py`.
    """

    product_id: int
    shared_ingredient_keys: list[str] = field(default_factory=list)
    shared_count: int = 0


@dataclass(frozen=True)
class RoutineRecommendation:
    """A full set of recommended products plus their explanations.

    Also carries the cold-start reference-user info (`recommender.
    cold_start_recommend` returns this for reporting/debugging purposes)
    so downstream consumers don't need a second call to reconstruct it.
    """

    products: list[RecommendedProduct]
    explanations: list[RecommendationExplanation] = field(default_factory=list)
    reference_user_id: int | None = None
    similarity: float | None = None

    def explanation_for(self, product_id: int) -> RecommendationExplanation | None:
        """Convenience lookup used by report/UI rendering."""
        for e in self.explanations:
            if e.product_id == product_id:
                return e
        return None
