"""
Guided quiz for the Routine Builder: captures the 4 fields the existing
recommender/severity models actually require (skin_type, skin_tone,
climate, diet) and nothing else.

Deliberately does NOT collect age/budget/concerns/allergies/preferred_routine
even though UserProfile supports them - see docs/adr/0001-domain-layer.md
and the approved Routine Builder implementation plan for why.

Presented as a single screen with visual "01-04" numbering, not a real
multi-page Streamlit wizard - see the implementation plan, Section F.
"""

from __future__ import annotations

from ...domain import UserProfile
from ...i18n import routine_strings, sort_values, value_label


def _options(users, column: str | None) -> list[str]:
    """Dataset-derived option list for one dropdown, or [] if the column
    doesn't exist in this dataset (defensive - matches app.py's existing
    `if colmap.skin_type: ...` guard pattern for Tab 1)."""
    if not column or column not in users.columns:
        return []
    return sort_values(users[column].dropna().astype(str).unique().tolist())


def validate_and_build_profile(raw: dict[str, str | None], colmap) -> UserProfile | None:
    """Pure, Streamlit-free validation + construction.

    `raw` maps the 4 logical field names ("skin_type", "skin_tone",
    "climate", "diet") to the value selected for it - or None if that
    column doesn't exist in this dataset and the field was skipped.

    Returns None if no fields could be validated at all (e.g. the dataset
    has none of the 4 required columns) - callers should treat this as
    "cannot build a profile from this dataset," not a normal empty state.
    """
    required = ("skin_type", "skin_tone", "climate", "diet")
    values: dict[str, str] = {}
    for field in required:
        value = raw.get(field)
        if value is not None:
            values[field] = str(value)

    if not values:
        return None

    return UserProfile(
        skin_type=values.get("skin_type", ""),
        skin_tone=values.get("skin_tone", ""),
        climate=values.get("climate", ""),
        diet=values.get("diet", ""),
    )


def render(users, colmap, locale: str = "tr") -> UserProfile | None:
    """Renders the 4-field quiz. Returns a freshly-built UserProfile only
    on the render where the submit button is pressed; otherwise None."""
    import streamlit as st

    t = routine_strings(locale)

    def show(value: str) -> str:
        return value_label(value, locale)

    st.markdown(f"##### {t['quiz_step_1']}")
    skin_type = None
    if colmap.skin_type:
        skin_type = st.selectbox(
            t["quiz_label_skin_type"], _options(users, colmap.skin_type),
            format_func=show, key="rb_q_skin_type"
        )

    st.markdown(f"##### {t['quiz_step_2']}")
    skin_tone = None
    if colmap.skin_tone:
        skin_tone = st.selectbox(
            t["quiz_label_skin_tone"], _options(users, colmap.skin_tone),
            format_func=show, key="rb_q_skin_tone"
        )

    st.markdown(f"##### {t['quiz_step_3']}")
    climate = None
    if colmap.climate:
        climate = st.selectbox(
            t["quiz_label_climate"], _options(users, colmap.climate), format_func=show, key="rb_q_climate"
        )

    st.markdown(f"##### {t['quiz_step_4']}")
    diet = None
    if colmap.diet:
        diet = st.selectbox(
            t["quiz_label_diet"], _options(users, colmap.diet),
            format_func=show, key="rb_q_diet"
        )

    submitted = st.button(t["submit_button"], type="primary", use_container_width=True, key="rb_submit")
    if not submitted:
        return None

    raw = {"skin_type": skin_type, "skin_tone": skin_tone, "climate": climate, "diet": diet}
    return validate_and_build_profile(raw, colmap)
