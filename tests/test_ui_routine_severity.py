from skincare.domain import FeatureContribution
from skincare.ui.routine.severity import (
    R2_RELIABLE_THRESHOLD,
    _concern_display_name,
    _concern_r2,
    bucket_severity,
    classify_reliability,
    humanize_contribution,
    humanize_top_contribution,
    level_label,
)


def test_bucket_severity_lower():
    assert bucket_severity(0.0) == "lower"
    assert bucket_severity(3.2) == "lower"


def test_bucket_severity_moderate():
    assert bucket_severity(3.34) == "moderate"
    assert bucket_severity(6.0) == "moderate"


def test_bucket_severity_higher():
    assert bucket_severity(6.67) == "higher"
    assert bucket_severity(10.0) == "higher"


def test_bucket_severity_boundaries_exact():
    assert bucket_severity(10.0 / 3.0 - 0.01) == "lower"
    assert bucket_severity(10.0 / 3.0) == "moderate"


def test_level_label_no_medical_wording():
    for level in ("lower", "moderate", "higher"):
        label = level_label(level)
        assert "hastalık" not in label.lower()
        assert "teşhis" not in label.lower()


def test_humanize_contribution_positive_shap_uses_noncausal_language():
    c = FeatureContribution(feature_key="Skin_Type_Oily", shap_value=0.42)
    sentence = humanize_contribution(c)
    assert sentence is not None
    assert "katkı sağladı" in sentence  # "contributed to," not "causes"/"increases"
    assert "artırır" not in sentence  # must not say "increases"


def test_humanize_contribution_negative_shap():
    c = FeatureContribution(feature_key="Climate_Dry", shap_value=-0.3)
    sentence = humanize_contribution(c)
    assert sentence is not None
    assert "daha düşük" in sentence


def test_humanize_contribution_unknown_prefix_returns_none():
    c = FeatureContribution(feature_key="Totally_Unknown_Column_Value", shap_value=0.1)
    assert humanize_contribution(c) is None


def test_humanize_top_contribution_picks_strongest_by_magnitude():
    contributions = [
        FeatureContribution(feature_key="Diet_Vegan", shap_value=0.05),
        FeatureContribution(feature_key="Skin_Type_Oily", shap_value=-0.9),
        FeatureContribution(feature_key="Climate_Humid", shap_value=0.3),
    ]
    sentence = humanize_top_contribution(contributions)
    assert sentence is not None
    assert "cilt tipin" in sentence.lower()


def test_humanize_top_contribution_empty_list_returns_none():
    assert humanize_top_contribution([]) is None


def test_concern_display_name_uses_i18n_table_when_present():
    assert _concern_display_name("Acne_Severity", {"Acne_Severity": "Akne"}) == "Akne"


def test_concern_display_name_falls_back_when_not_in_table():
    assert _concern_display_name("Unknown_Concern_Severity", {}) == "Unknown Concern"


# --- classify_reliability: exact audited values ---

def test_classify_reliability_aging_is_limited():
    assert classify_reliability(-0.038891) == "limited"


def test_classify_reliability_acne_is_reliable():
    assert classify_reliability(0.758724) == "reliable"


def test_classify_reliability_pigmentation_is_reliable():
    assert classify_reliability(0.939795) == "reliable"


def test_classify_reliability_sensitivity_is_reliable():
    assert classify_reliability(0.977487) == "reliable"


def test_classify_reliability_dryness_is_reliable():
    assert classify_reliability(0.980480) == "reliable"


def test_classify_reliability_boundary_exactly_zero_is_limited():
    """R² == 0 means 'no better than the naive mean baseline' - not an
    improvement, so it must not be classified reliable."""
    assert classify_reliability(0.0) == "limited"


def test_classify_reliability_boundary_just_above_zero_is_reliable():
    assert classify_reliability(0.0001) == "reliable"


def test_classify_reliability_boundary_just_below_zero_is_limited():
    assert classify_reliability(-0.0001) == "limited"


def test_classify_reliability_matches_threshold_constant():
    assert classify_reliability(R2_RELIABLE_THRESHOLD) == "limited"


def test_concern_r2_looks_up_correct_row():
    import pandas as pd

    report = pd.DataFrame([
        {"target": "Acne_Severity", "MAE": 1.27, "R2": 0.759},
        {"target": "Aging_Severity", "MAE": 1.12, "R2": -0.039},
    ])
    assert _concern_r2(report, "Acne_Severity") == 0.759
    assert _concern_r2(report, "Aging_Severity") == -0.039


def test_concern_r2_missing_concern_returns_none():
    import pandas as pd

    report = pd.DataFrame([{"target": "Acne_Severity", "MAE": 1.27, "R2": 0.759}])
    assert _concern_r2(report, "Dryness_Severity") is None


def test_concern_r2_empty_report_returns_none():
    import pandas as pd

    assert _concern_r2(pd.DataFrame(), "Acne_Severity") is None
