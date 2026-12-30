import pandas as pd

from skincare.data import detect_columns, load_data


def test_detect_columns_standard_names():
    users = pd.DataFrame({
        "User_ID": [1, 2],
        "Skin_Type": ["Oily", "Dry"],
        "Skin_Tone": ["Fair", "Medium"],
        "Climate": ["Humid", "Dry"],
        "Diet": ["Vegan", "Balanced"],
        "Acne_Severity": [0.2, 0.5],
        "Dryness_Severity": [0.1, 0.7],
    })
    products = pd.DataFrame({
        "Product_ID": [10, 20],
        "Ingredients": ["water,glycerin", "niacinamide,water"],
    })
    interactions = pd.DataFrame({
        "User_ID": [1, 2],
        "Product_ID": [10, 20],
        "User_Rating": [4.5, 3.0],
    })

    colmap = detect_columns(users, products, interactions)

    assert colmap.user_id == "User_ID"
    assert colmap.product_id == "Product_ID"
    assert colmap.ingredients == "Ingredients"
    assert colmap.rating == "User_Rating"
    assert colmap.skin_type == "Skin_Type"
    assert colmap.skin_tone == "Skin_Tone"
    assert set(colmap.severity_cols) == {"Acne_Severity", "Dryness_Severity"}


def test_detect_columns_missing_ingredients_raises():
    users = pd.DataFrame({"User_ID": [1]})
    products = pd.DataFrame({"Product_ID": [10], "SomethingElse": ["x"]})
    interactions = pd.DataFrame({"User_ID": [1], "Product_ID": [10]})

    try:
        detect_columns(users, products, interactions)
        assert False, "ValueError bekleniyordu"
    except ValueError:
        pass


def test_load_data_real_csvs():
    """Gerçek proje verisiyle uçtan uca yükleme testi."""
    from pathlib import Path
    data_dir = Path(__file__).resolve().parent.parent / "data"
    if not (data_dir / "users.csv").exists():
        import pytest
        pytest.skip("data/ klasöründe gerçek CSV'ler bulunamadı, test atlanıyor.")

    users, products, interactions, colmap = load_data(data_dir)
    assert len(users) > 0
    assert len(products) > 0
    assert len(interactions) > 0
    assert colmap.user_id in users.columns
    assert colmap.product_id in products.columns
