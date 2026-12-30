"""
Severity presentation for the Routine Builder.

Two pure, Streamlit-free functions do the actual translation work
(bucket_severity, humanize_contribution); render() is the only function
here that touches st.*, building its own gauge markup.

All user-facing copy is sourced from skincare.i18n (routine_strings() /
load_translations()) - no hardcoded Turkish/English strings live in this
file. See the approved implementation plan for the language rules:
- Levels are named "Lower/Moderate/Higher estimated concern," never a
  medical-sounding term, and the raw 0-10 number is secondary detail only.
- SHAP explanations describe model contribution, not real-world causation
  ("contributed to a higher estimated level," never "X increases Y").
"""

from __future__ import annotations

from ...domain import FeatureContribution, SeverityPrediction
from ...i18n import load_translations, routine_strings, value_label
from . import components

# Fixed 0-10 scale, matching the existing gauges in app.py
# (render_severity_gauges(..., max_value=10.0)) for consistency across
# tabs - see the implementation plan's Section M for why this is a
# deliberate choice, not an oversight, despite some concerns' training
# data not reaching 10 in practice.
_MAX_VALUE = 10.0

# Reliability threshold on held-out R² (see docs/adr/0007-severity-reliability-communication.md).
# R² > 0 is not an arbitrary quality bar (e.g. "R² >= 0.5 is good fit") - it
# is the mathematical definition of whether a regression model explains more
# variance than simply predicting the target's mean. R² <= 0 means the model
# is no better (or actively worse) than a naive constant predictor. The
# audited per-concern values give this an unambiguous, wide-margin split:
# Aging R²=-0.039 (below zero) vs. the next-lowest, Acne R²=0.759
# (Pigmentation 0.940, Sensitivity 0.977, Dryness 0.980) - no value falls
# anywhere near the threshold.
R2_RELIABLE_THRESHOLD = 0.0

# Known {ColumnName}_ prefixes this dataset's OneHotEncoder produces
# (confirmed via OneHotEncoder.get_feature_names_out during plan review),
# mapped to the i18n key holding that column's display phrase.
_KNOWN_PREFIXES = {
    "Skin_Type_": "feature_phrase_skin_type",
    "Skin_Tone_": "feature_phrase_skin_tone",
    "Climate_": "feature_phrase_climate",
    "Diet_": "feature_phrase_diet",
}


def classify_reliability(r2: float) -> str:
    """Classifies a concern's estimate reliability from its held-out R².

    Pure function, no Streamlit, no i18n - just the classification
    decision, so it's directly unit-testable against the audited values.
    """
    return "reliable" if r2 > R2_RELIABLE_THRESHOLD else "limited"


def _concern_r2(concern_report, concern_key: str) -> float | None:
    """Looks up one concern's R² from the existing concern_report dataframe
    (produced by concern.train_severity_regressor, unmodified). Mirrors the
    row-lookup pattern already used by components.performance_note for the
    same dataframe. Returns None if unavailable (defensive)."""
    if concern_report is None or concern_report.empty:
        return None
    row = concern_report[concern_report["target"] == concern_key]
    if row.empty:
        return None
    return float(row.iloc[0]["R2"])


def bucket_severity(value: float, max_value: float = _MAX_VALUE) -> str:
    """Maps a raw 0-10 severity value to one of 3 plain-language levels.

    Pure function - no Streamlit, no i18n lookup (that's the caller's job),
    just the bucketing decision itself so it's directly unit-testable.
    """
    if value < max_value / 3.0:
        return "lower"
    if value < max_value * 2.0 / 3.0:
        return "moderate"
    return "higher"


def level_label(level: str, locale: str = "tr") -> str:
    """Display text for a bucket key, e.g. 'lower' -> 'Düşük tahmini seviye'."""
    t = routine_strings(locale)
    return t.get(f"severity_level_{level}", level)


def _concern_display_name(concern_key: str, concern_names: dict[str, str]) -> str:
    """Looks up the i18n display name for a concern (e.g. "Akne"),
    falling back to a mangled version of the raw column name only if the
    concerns table doesn't have an entry - matches the fallback already
    used elsewhere in this codebase for the same purpose."""
    return concern_names.get(
        concern_key, concern_key.replace("_", " ").replace("Severity", "").strip()
    )


def humanize_contribution(contribution: FeatureContribution, locale: str = "tr") -> str | None:
    """Turns one (feature_key, shap_value) pair into a non-causal sentence.

    Returns None if feature_key doesn't match a known column prefix
    (defensive - a differently-shaped dataset shouldn't crash this, just
    silently contribute nothing for that one feature).
    """
    t = routine_strings(locale)
    for prefix, phrase_key in _KNOWN_PREFIXES.items():
        if contribution.feature_key.startswith(prefix):
            value = contribution.feature_key[len(prefix):]
            direction_key = "contribution_direction_higher" if contribution.shap_value >= 0 \
                else "contribution_direction_lower"
            return t["contribution_template"].format(
                feature_phrase=t[phrase_key].capitalize(),
                value=value_label(value, locale),
                direction=t[direction_key],
            )
    return None


def humanize_top_contribution(
    contributions: list[FeatureContribution], locale: str = "tr"
) -> str | None:
    """Convenience: humanize only the single strongest contribution, since
    the primary Skin Report view shows one sentence per concern, not a
    full table (decision 9 - no raw SHAP table in the primary experience)."""
    if not contributions:
        return None
    strongest = max(contributions, key=lambda c: abs(c.shap_value))
    return humanize_contribution(strongest, locale)


def render(
    prediction: SeverityPrediction,
    *,
    palette: dict[str, str],
    severity_color_fn,
    concern_report=None,
    locale: str = "tr",
) -> None:
    """Renders plain-language levels + gauges + one humanized sentence per
    concern.

    Builds its own gauge markup (reusing the .gauge-row/.gauge-label/
    .gauge-track/.gauge-fill CSS classes already defined once in app.py's
    inject_css() - shared, global styling, not tied to any one tab)
    instead of calling app.py's existing render_severity_gauges(): that
    function labels each row from the raw column name (e.g. "Acne", in
    English) with no i18n lookup, which would show an English gauge label
    directly above this file's own Turkish concern name for the same
    concern. Reusing the CSS class names keeps the visual identical to
    the existing gauges; only the label source differs, and only within
    this new tab - render_severity_gauges() itself is untouched, so
    Tab 1's existing gauges are unaffected (additive-only constraint).

    palette/severity_color_fn are taken via dependency injection rather
    than imported from app.py directly: app.py calls st.set_page_config()
    at module level with no re-entry guard, so `from app import ...` from
    inside this package would re-execute it and crash Streamlit.

    The gauge itself (scale, colors, fill) is unchanged regardless of a
    concern's reliability - see docs/adr/0007: differentiation happens
    only in the explanatory text below the gauge, preserving the existing
    0-10 gauge convention.
    """
    import streamlit as st

    t = routine_strings(locale)
    concern_names = load_translations(locale).get("concerns", {})

    st.caption(t["severity_disclaimer"])

    gauge_html = ""
    for score in prediction.scores:
        pretty_concern = _concern_display_name(score.concern_key, concern_names)
        ratio = min(max(score.value / _MAX_VALUE, 0), 1) * 100
        color = severity_color_fn(score.value, _MAX_VALUE)
        gauge_html += f"""
        <div class="gauge-row">
            <div class="gauge-label">
                <span>{pretty_concern}</span><span>{score.value:.2f} / {_MAX_VALUE:.0f}</span>
            </div>
            <div class="gauge-track">
                <div class="gauge-fill" style="width:{ratio:.1f}%; background:{color};"></div>
            </div>
        </div>
        """
    st.markdown(gauge_html, unsafe_allow_html=True)

    for score in prediction.scores:
        level = bucket_severity(score.value, _MAX_VALUE)
        label = level_label(level, locale)
        pretty_concern = _concern_display_name(score.concern_key, concern_names)

        r2 = _concern_r2(concern_report, score.concern_key)
        reliability = classify_reliability(r2) if r2 is not None else "reliable"

        if reliability == "limited":
            # Decision: no SHAP "why" sentence, no standard performance
            # sentence (which would state a specific MAE as if it carried
            # the same meaning as for a well-fit concern) - a single,
            # honest, plain-language note instead.
            note = t["reliability_limited_note"]
        else:
            explanation = next(
                (e for e in prediction.explanations if e.concern_key == score.concern_key), None
            )
            sentence = (
                humanize_top_contribution(explanation.top_contributions, locale)
                if explanation else None
            )
            performance = components.performance_note(concern_report, score.concern_key, locale)
            note = " ".join(part for part in (sentence, performance) if part)

        color = severity_color_fn(score.value, _MAX_VALUE)
        value_caption = t["severity_value_caption"].format(
            value=f"{score.value:.1f}", max_value=f"{_MAX_VALUE:.0f}"
        )
        st.markdown(
            f'<div class="info-card" style="border-left: 4px solid {color};">'
            f"<b>{pretty_concern}</b> — {label} "
            f'<span style="color:{palette["text_muted"]}; font-size:0.85em;">{value_caption}</span>'
            + (f"<br><span style='font-size:0.9em;'>{note}</span>" if note else "")
            + "</div>",
            unsafe_allow_html=True,
        )
