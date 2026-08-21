"""
Severity service.

Wraps `concern.predict_severity` and `explainability.explain_severity_prediction`
(both unchanged) behind a single call that takes/returns domain objects
instead of dicts. Contains no Streamlit import and no business logic beyond
translating between dict-based and dataclass-based representations, so it can
be called identically from the Streamlit UI today and a FastAPI endpoint
later (see docs/adr/0002-services-vs-ui.md).

Failure contract: if SHAP is unavailable, `predict()` returns a
`SeverityPrediction` with `explanations=[]` rather than raising - the
try/except lives here, once, instead of being duplicated in every caller.
"""

from __future__ import annotations

from ..concern import ConcernArtifacts, predict_severity
from ..data import ColumnMap
from ..domain import (
    FeatureContribution,
    SeverityExplanation,
    SeverityPrediction,
    SeverityScore,
    UserProfile,
)
from ..explainability import explain_severity_prediction


def predict(
    profile: UserProfile,
    colmap: ColumnMap,
    concern_artifacts: ConcernArtifacts,
    with_explanation: bool = True,
    top_n_features: int = 5,
) -> SeverityPrediction:
    """Predict severity scores (and optionally SHAP explanations) for a profile.

    Parameters
    ----------
    profile : the user's inputs.
    colmap : dataset column map (see `data.ColumnMap`), used to build the
        raw feature dict `predict_severity`/`explain_severity_prediction`
        expect.
    concern_artifacts : trained artifacts from
        `infrastructure.model_loader.train_or_load_concern`.
    with_explanation : if False, skips the SHAP call entirely (cheaper, used
        where only the numeric score is needed).
    """
    raw_profile = profile.to_feature_dict(colmap)
    raw_scores = predict_severity(concern_artifacts, raw_profile)
    scores = [SeverityScore(concern_key=k, value=v) for k, v in raw_scores.items()]

    explanations: list[SeverityExplanation] = []
    if with_explanation:
        try:
            raw_explanations = explain_severity_prediction(
                concern_artifacts, raw_profile, top_n=top_n_features
            )
        except ImportError:
            raw_explanations = {}
        for concern_key, contributions in raw_explanations.items():
            explanations.append(
                SeverityExplanation(
                    concern_key=concern_key,
                    top_contributions=[
                        FeatureContribution(
                            feature_key=c["feature"], shap_value=c["shap_value"]
                        )
                        for c in contributions
                    ],
                )
            )

    return SeverityPrediction(scores=scores, explanations=explanations)
