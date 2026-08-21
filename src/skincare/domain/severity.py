"""
Severity prediction domain objects.

These wrap the output of `concern.predict_severity` and
`explainability.explain_severity_prediction` into typed, immutable objects.

Deliberately kept translation-agnostic: `FeatureContribution.feature_key` and
`SeverityScore.concern_key` are the raw dataset column names (e.g.
"Skin_Type_Oily", "Acne_Severity"), not display sentences. Turning a key into
a human sentence in a given language is a rendering concern, not a domain
concern - see `docs/adr/0001-domain-layer.md`. The i18n string tables in
`skincare/i18n/` are the intended home for that mapping once it's built.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FeatureContribution:
    """A single feature's contribution to a severity prediction (SHAP value)."""

    feature_key: str
    shap_value: float


@dataclass(frozen=True)
class SeverityScore:
    """The predicted numeric severity for one concern (e.g. Acne)."""

    concern_key: str
    value: float


@dataclass(frozen=True)
class SeverityExplanation:
    """The top feature contributions behind one concern's predicted score."""

    concern_key: str
    top_contributions: list[FeatureContribution] = field(default_factory=list)


@dataclass(frozen=True)
class SeverityPrediction:
    """Full severity prediction result for a `UserProfile`.

    `explanations` is empty (not omitted/None) when SHAP is unavailable or
    was not requested - callers should treat an empty list as "no explanation
    available" rather than an error state, matching the graceful-degradation
    contract already established in `explainability.py`.
    """

    scores: list[SeverityScore]
    explanations: list[SeverityExplanation] = field(default_factory=list)

    def score_for(self, concern_key: str) -> float | None:
        """Convenience lookup used by report/UI rendering."""
        for s in self.scores:
            if s.concern_key == concern_key:
                return s.value
        return None
