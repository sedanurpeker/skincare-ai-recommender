"""
Domain layer: framework-independent value objects shared by services, the
Streamlit UI, and (in the future) a REST API and PDF export.

See docs/adr/0001-domain-layer.md for the rationale.
"""

from __future__ import annotations

from .profile import UserProfile
from .recommendation import RecommendationExplanation, RecommendedProduct, RoutineRecommendation
from .report import SkinReport
from .severity import FeatureContribution, SeverityExplanation, SeverityPrediction, SeverityScore

__all__ = [
    "UserProfile",
    "RecommendedProduct",
    "RecommendationExplanation",
    "RoutineRecommendation",
    "SkinReport",
    "FeatureContribution",
    "SeverityExplanation",
    "SeverityPrediction",
    "SeverityScore",
]
