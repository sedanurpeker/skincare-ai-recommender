"""
Recommendation presentation for the Routine Builder.

explain_product() is pure and Streamlit-free; render() is the only
function here that touches st.*. All user-facing copy is sourced from
skincare.i18n - no hardcoded Turkish/English strings live in this file.

No product categories or AM/PM sequencing are invented here - the dataset
has no such column (confirmed: products.csv has only Product_ID, Brand,
Price, Ingredients). This renders a curated list, not a step-sequenced
routine.
"""

from __future__ import annotations

from ...domain import RecommendationExplanation, RoutineRecommendation
from ...i18n import routine_strings, value_label


def explain_product(explanation: RecommendationExplanation | None, locale: str = "tr") -> str:
    """Turns one RecommendationExplanation into a plain-language sentence.

    If shared ingredients exist, names them. If none exist (or no
    explanation is available at all), falls back to the existing concept
    already used elsewhere in the app (Tab 1's explanation expander): the
    recommendation comes from patterns learned across similar user
    profiles, not from an ingredient match specifically - wording
    deliberately mirrors the existing phrase for a consistent voice
    across old and new tabs.
    """
    t = routine_strings(locale)
    if explanation is None or explanation.shared_count == 0:
        return t["why_this_fallback"]

    ingredients = ", ".join(value_label(key, locale) for key in explanation.shared_ingredient_keys)
    if explanation.shared_count == 1:
        return t["why_this_shared_single"].format(ingredients=ingredients)
    return t["why_this_shared_multi"].format(count=explanation.shared_count, ingredients=ingredients)


def _ingredient_chips_html(ingredients: list[str]) -> str:
    """Same badge markup Tab 1's existing explanation expander already
    uses (src/app.py, shared-ingredient chip block) - reused verbatim for
    visual consistency between the old and new tabs, not reinvented."""
    return " ".join(
        f'<span class="badge badge-green" style="margin:2px;">{ing}</span>' for ing in ingredients
    )


def render(routine: RoutineRecommendation, locale: str = "tr") -> None:
    """Renders 3-5 curated product cards, each with one why-sentence.

    No raw relevance-score number is shown in this primary view -
    RecommendedProduct.score exists on the domain object but is
    deliberately not rendered here.
    """
    import streamlit as st

    t = routine_strings(locale)

    if not routine.products:
        st.info(t["no_products_found"])
        return

    for product in routine.products:
        explanation = routine.explanation_for(product.product_id)
        why = explain_product(explanation, locale)

        with st.container(border=True):
            header = f"**{product.brand}**" if product.brand else f"**#{product.product_id}**"
            if product.price is not None:
                header += f"  ·  {product.price:.0f}{t['price_suffix']}"
            st.markdown(header)
            st.caption(why)
            if explanation and explanation.shared_ingredient_keys:
                chips_html = _ingredient_chips_html(
                    [value_label(key, locale) for key in explanation.shared_ingredient_keys]
                )
                st.markdown(chips_html, unsafe_allow_html=True)
