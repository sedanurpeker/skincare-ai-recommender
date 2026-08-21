from skincare.domain import RecommendationExplanation
from skincare.ui.routine.recommendations import _ingredient_chips_html, explain_product


def test_explain_product_with_shared_ingredients():
    exp = RecommendationExplanation(
        product_id=1, shared_ingredient_keys=["Retinol", "Ceramides"], shared_count=2
    )
    text = explain_product(exp)
    assert "Retinol" in text
    assert "Ceramides" in text
    assert "2" in text


def test_explain_product_singular_wording_for_one_ingredient():
    exp = RecommendationExplanation(product_id=1, shared_ingredient_keys=["Retinol"], shared_count=1)
    text = explain_product(exp)
    assert "Retinol" in text
    assert "ortak bir bileşen" in text


def test_explain_product_no_shared_ingredients_uses_pattern_fallback():
    exp = RecommendationExplanation(product_id=1, shared_ingredient_keys=[], shared_count=0)
    text = explain_product(exp)
    assert "örüntü" in text  # matches the existing app's established fallback concept
    assert "ortak bileşen bulunamadı" in text


def test_explain_product_none_explanation_uses_pattern_fallback():
    text = explain_product(None)
    assert "örüntü" in text


def test_ingredient_chips_html_renders_one_span_per_ingredient():
    html = _ingredient_chips_html(["Retinol", "Ceramides"])
    assert html.count('class="badge badge-green"') == 2
    assert "Retinol" in html
    assert "Ceramides" in html


def test_ingredient_chips_html_empty_list_returns_empty_string():
    assert _ingredient_chips_html([]) == ""
