"""
SkinReport domain object.

The single artifact the "Personalized Routine Builder" product experience
produces: a user's profile, their predicted severity, and their recommended
routine, composed together with provenance metadata.

This is the reuse seam the redesign was built around: the same `SkinReport`
instance returned by `services.report_service.build(...)` is what
`ui/routine/report.py` renders, what a future PDF/PNG export would serialize,
and what a future FastAPI `/report` endpoint would return as JSON - no
adapter layer required in any of those three cases.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from .profile import UserProfile
from .recommendation import RoutineRecommendation
from .severity import SeverityPrediction


@dataclass(frozen=True)
class SkinReport:
    """A complete, point-in-time skin report for one `UserProfile`.

    Attributes
    ----------
    model_version, dataset_version:
        Provenance metadata identifying which trained artifacts and which
        dataset snapshot produced this report. Populated from
        `infrastructure.model_loader` at report-build time. Defaults to
        "unknown" rather than `None` so string rendering (UI, PDF, JSON)
        never has to null-check them.
    """

    profile: UserProfile
    severity: SeverityPrediction
    routine: RoutineRecommendation
    generated_at: datetime
    model_version: str = "unknown"
    dataset_version: str = "unknown"
