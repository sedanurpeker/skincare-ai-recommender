from datetime import datetime, timezone

import pytest

from skincare.domain import (
    FeatureContribution,
    RecommendationExplanation,
    RecommendedProduct,
    RoutineRecommendation,
    SeverityExplanation,
    SeverityPrediction,
    SeverityScore,
    SkinReport,
    UserProfile,
)


class FakeColmap:
    skin_type = "Skin_Type"
    skin_tone = "Skin_Tone"
    climate = "Climate"
    diet = "Diet"


def test_user_profile_required_fields_only():
    """Optional fields must not be required and must default sensibly."""
    profile = UserProfile(skin_type="Oily", skin_tone="Fair", climate="Humid", diet="Vegan")
    assert profile.age is None
    assert profile.budget is None
    assert profile.concerns == []
    assert profile.allergies == []
    assert profile.preferred_routine is None
    assert profile.extra_attributes == {}


def test_user_profile_optional_fields_can_be_set():
    profile = UserProfile(
        skin_type="Oily", skin_tone="Fair", climate="Humid", diet="Vegan",
        age=29, budget="High", concerns=["Acne"], allergies=["Fragrance"],
        preferred_routine="Minimal",
    )
    assert profile.age == 29
    assert profile.budget == "High"
    assert profile.concerns == ["Acne"]


def test_user_profile_is_immutable():
    profile = UserProfile(skin_type="Oily", skin_tone="Fair", climate="Humid", diet="Vegan")
    with pytest.raises(Exception):
        profile.skin_type = "Dry"  # type: ignore[misc]


def test_user_profile_to_feature_dict_uses_colmap_column_names():
    profile = UserProfile(skin_type="Oily", skin_tone="Fair", climate="Humid", diet="Vegan")
    raw = profile.to_feature_dict(FakeColmap())
    assert raw == {"Skin_Type": "Oily", "Skin_Tone": "Fair", "Climate": "Humid", "Diet": "Vegan"}


def test_severity_prediction_score_for():
    pred = SeverityPrediction(
        scores=[SeverityScore(concern_key="Acne_Severity", value=0.4)],
        explanations=[
            SeverityExplanation(
                concern_key="Acne_Severity",
                top_contributions=[FeatureContribution(feature_key="Skin_Type_Oily", shap_value=0.2)],
            )
        ],
    )
    assert pred.score_for("Acne_Severity") == 0.4
    assert pred.score_for("Nonexistent") is None


def test_routine_recommendation_explanation_for():
    routine = RoutineRecommendation(
        products=[RecommendedProduct(product_id=1, score=0.9, brand="A", price=20.0)],
        explanations=[
            RecommendationExplanation(product_id=1, shared_ingredient_keys=["water"], shared_count=1)
        ],
        reference_user_id=42,
        similarity=0.87,
    )
    assert routine.explanation_for(1).shared_count == 1
    assert routine.explanation_for(999) is None


def test_skin_report_defaults_provenance_to_unknown():
    profile = UserProfile(skin_type="Oily", skin_tone="Fair", climate="Humid", diet="Vegan")
    report = SkinReport(
        profile=profile,
        severity=SeverityPrediction(scores=[]),
        routine=RoutineRecommendation(products=[]),
        generated_at=datetime.now(timezone.utc),
    )
    assert report.model_version == "unknown"
    assert report.dataset_version == "unknown"
