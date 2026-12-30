import pandas as pd

from skincare.preprocess import add_clean_columns, clean_ingredients, tokenize_ingredients


def test_clean_ingredients_basic():
    raw = "Water_Aqua; Glycerin/Niacinamide"
    cleaned = clean_ingredients(raw)
    assert "water aqua" in cleaned
    assert ";" not in cleaned
    assert "/" not in cleaned


def test_clean_ingredients_nan():
    assert clean_ingredients(float("nan")) == ""


def test_tokenize_ingredients_comma_separated():
    cleaned = "water, glycerin, niacinamide"
    tokens = tokenize_ingredients(cleaned)
    assert tokens == ["water", "glycerin", "niacinamide"]


def test_tokenize_ingredients_empty():
    assert tokenize_ingredients("") == []


def test_add_clean_columns():
    df = pd.DataFrame({"Ingredients": ["Water_Aqua,Glycerin", None]})
    out = add_clean_columns(df, "Ingredients")
    assert "ingredients_clean" in out.columns
    assert "ingredients_tokens" in out.columns
    assert out.loc[1, "ingredients_clean"] == ""
    assert out.loc[1, "ingredients_tokens"] == []
