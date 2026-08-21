"""
Report service.

Composes `severity_service.predict` and `recommendation_service.recommend_routine`
into a single `SkinReport`, stamped with provenance metadata (model/dataset
version) from `infrastructure.model_loader`. This is the top-level entry
point the Routine Builder UI (and, later, a FastAPI `/report` endpoint) calls.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from ..domain import SkinReport, UserProfile
from ..infrastructure.model_loader import TrainedArtifacts, dataset_version
from . import recommendation_service, severity_service


def build(
    profile: UserProfile,
    users: pd.DataFrame,
    products: pd.DataFrame,
    interactions: pd.DataFrame,
    colmap,
    artifacts: TrainedArtifacts,
    data_dir: str,
    k: int = 5,
) -> SkinReport:
    """Build a complete `SkinReport` for the given profile.

    Parameters
    ----------
    artifacts : the `TrainedArtifacts` returned by
        `infrastructure.model_loader.load_all_artifacts`, supplying both the
        severity and recommender artifacts this composes over.
    data_dir : passed through to `dataset_version` for provenance stamping.
    """
    severity = severity_service.predict(
        profile=profile,
        colmap=colmap,
        concern_artifacts=artifacts.concern,
    )
    routine = recommendation_service.recommend_routine(
        profile=profile,
        users=users,
        products=products,
        interactions=interactions,
        colmap=colmap,
        recommender_artifacts=artifacts.recommender,
        bundle=artifacts.bundle,
        k=k,
    )

    return SkinReport(
        profile=profile,
        severity=severity,
        routine=routine,
        generated_at=datetime.now(timezone.utc),
        model_version=artifacts.model_version,
        dataset_version=dataset_version(data_dir),
    )
