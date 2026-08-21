"""
UserProfile domain object.

Represents the demographic/clinical inputs a user provides (via the Streamlit
quiz today; via a REST payload or mobile client tomorrow). This is a plain
dataclass with no framework dependency, so the same object can be built and
consumed by Streamlit, FastAPI, or a future mobile client without adapters.

Required fields mirror the columns `features.build_user_features` /
`concern.train_severity_regressor` already consume (skin_type, skin_tone,
climate, diet). Optional fields are forward-compatible additions for future
features (budget-aware filtering, allergy exclusion, routine personalization)
and default to `None` / empty collections so existing construction sites are
unaffected until those features are built.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..data import ColumnMap


@dataclass(frozen=True)
class UserProfile:
    """A user's profile as captured by the quiz / API / mobile client.

    Attributes
    ----------
    skin_type, skin_tone, climate, diet:
        Required categorical inputs consumed by the severity model and the
        recommender's cold-start path.
    age:
        Optional; not yet consumed by any model, reserved for future
        age-aware personalization.
    budget:
        Optional budget tier (e.g. "Low"/"Medium"/"High"), reserved for a
        future price-range filter on recommendations.
    concerns:
        Optional list of user-declared concerns (e.g. ["Acne", "Dryness"]),
        reserved for future concern-prioritized routines.
    allergies:
        Optional list of ingredients to exclude from recommendations.
    preferred_routine:
        Optional free-text/enum routine preference (e.g. "Minimal", "Full").
    extra_attributes:
        Escape hatch for any additional dataset-detected columns
        (see `data.ColumnMap`) that don't yet have a dedicated field.
    """

    skin_type: str
    skin_tone: str
    climate: str
    diet: str

    age: int | None = None
    budget: str | None = None
    concerns: list[str] = field(default_factory=list)
    allergies: list[str] = field(default_factory=list)
    preferred_routine: str | None = None
    extra_attributes: dict[str, str] = field(default_factory=dict)

    def to_feature_dict(self, colmap: ColumnMap) -> dict[str, str]:
        """Map this profile onto the dataset's *detected* column names.

        `concern.predict_severity` / `recommender.cold_start_recommend` both
        expect a flat `{column_name: value}` dict keyed by whatever column
        names `data.detect_columns` found in the actual CSVs (which are not
        guaranteed to be "Skin_Type" etc. - see `data.py`'s auto-detection
        docstring). Building the dict here, keyed via `colmap`, keeps this
        profile usable across datasets with different column naming.
        """
        mapping = {
            colmap.skin_type: self.skin_type,
            colmap.skin_tone: self.skin_tone,
            colmap.climate: self.climate,
            colmap.diet: self.diet,
        }
        out = {col: val for col, val in mapping.items() if col}
        out.update(self.extra_attributes)
        return out
