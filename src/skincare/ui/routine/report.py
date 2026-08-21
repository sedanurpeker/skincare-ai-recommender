"""
"Your Routine" tab orchestrator.

The single call site for services.report_service.build() in the entire UI -
every other file in this package works off the already-built SkinReport,
never re-derives it.

Caching rule: profile equality is the cache key, not hash(UserProfile)
treated as a persistent identifier. UserProfile is a frozen dataclass
(ADR 0004), so `!=` here is real structural equality, not identity
comparison.
"""

from __future__ import annotations

import logging

import pandas as pd

from ...domain import SkinReport
from ...i18n import routine_strings
from . import components, quiz, recommendations, severity

logger = logging.getLogger(__name__)


def should_rebuild_report(cached_profile, cached_report, current_profile) -> bool:
    """Pure caching predicate, extracted so it's testable without a
    Streamlit session.

    Equality is the real cache key - not hash(UserProfile) treated as a
    persistent identifier. UserProfile is a frozen dataclass (ADR 0004),
    so `!=` here is real structural equality, not identity comparison.
    """
    return cached_report is None or cached_profile != current_profile


def render(
    users: pd.DataFrame,
    products: pd.DataFrame,
    interactions: pd.DataFrame,
    colmap,
    bundle,
    recommender_artifacts,
    concern_artifacts,
    concern_report: pd.DataFrame,
    data_dir: str,
    *,
    palette: dict[str, str],
    severity_color_fn,
    k: int = 5,
    locale: str = "tr",
) -> None:
    """Renders the whole "Your Routine" tab.

    Takes the already-loaded bundle/recommender_artifacts/concern_artifacts/
    concern_report directly (the same objects app.py's other 5 tabs already
    use) rather than a pre-built TrainedArtifacts - app.py assembles one
    TrainedArtifacts locally at the call site instead, keeping this
    function's dependency surface minimal and directly testable without
    importing infrastructure types.
    """
    import streamlit as st

    from ...infrastructure.model_loader import MODEL_VERSION, TrainedArtifacts
    from ...services import report_service

    t = routine_strings(locale)

    st.markdown(f"### {t['welcome_title']}")
    st.caption(t["welcome_subtitle"])

    if not st.session_state.get("rb_started", False):
        if st.button(t["submit_button"], type="primary", use_container_width=True, key="rb_start"):
            st.session_state["rb_started"] = True
            st.rerun()
        return

    st.divider()

    new_profile = quiz.render(users, colmap, locale)
    if new_profile is not None:
        st.session_state["rb_profile"] = new_profile

    profile = st.session_state.get("rb_profile")
    if profile is None:
        st.info(t["empty_state"])
        return

    cached_profile = st.session_state.get("rb_report_profile")
    cached_report: SkinReport | None = st.session_state.get("rb_report")

    if should_rebuild_report(cached_profile, cached_report, profile):
        with st.spinner(t["loading_text"]):
            artifacts = TrainedArtifacts(
                bundle=bundle,
                recommender=recommender_artifacts,
                concern=concern_artifacts,
                concern_report=concern_report,
                model_version=MODEL_VERSION,
            )
            try:
                report = report_service.build(
                    profile=profile, users=users, products=products,
                    interactions=interactions, colmap=colmap, artifacts=artifacts,
                    data_dir=data_dir, k=k,
                )
            except Exception:
                logger.exception("Rutin oluşturma başarısız oldu.")
                st.error(t["error_state"])
                return
        st.session_state["rb_report"] = report
        st.session_state["rb_report_profile"] = profile
    else:
        assert cached_report is not None  # guaranteed by should_rebuild_report False-path
        report = cached_report

    st.markdown(t["severity_section_heading"])
    severity.render(
        report.severity,
        palette=palette,
        severity_color_fn=severity_color_fn,
        locale=locale,
    )
    perf_note = components.aggregate_performance_note(concern_report, locale)
    if perf_note:
        st.caption(perf_note)

    st.markdown(t["products_section_heading"])
    recommendations.render(report.routine, locale)

    st.divider()
    components.render_disclaimer(locale)
