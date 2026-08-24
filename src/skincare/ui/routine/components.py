"""
Shared, presentation-only helpers used by 2+ files in ui/routine/.

Nothing here calls a service or ML function directly - these only format
already-computed values (pandas rows, plain strings) into copy. All
user-facing text is sourced from skincare.i18n.
"""

from __future__ import annotations

import pandas as pd

from ...i18n import routine_strings


def disclaimer_text(locale: str = "tr") -> str:
    """A short, honest AI-guidance disclaimer, kept as a pure string so it
    can be unit-tested for wording without a Streamlit run."""
    return routine_strings(locale)["disclaimer"]


def performance_note(concern_report: pd.DataFrame, concern_key: str, locale: str = "tr") -> str | None:
    """Turns one row of the existing MAE/R2 concern_report dataframe
    (produced by concern.train_severity_regressor, unmodified) into one
    sentence.

    Explicitly a "model performance" / "typical error" statement, never a
    "confidence score". Returns None if the concern isn't present in the
    report (defensive).
    """
    if concern_report is None or concern_report.empty:
        return None
    row = concern_report[concern_report["target"] == concern_key]
    if row.empty:
        return None
    mae = float(row.iloc[0]["MAE"])
    return routine_strings(locale)["performance_note_template"].format(mae=f"{mae:.1f}")


def render_disclaimer(locale: str = "tr") -> None:
    import streamlit as st

    st.warning(disclaimer_text(locale))
