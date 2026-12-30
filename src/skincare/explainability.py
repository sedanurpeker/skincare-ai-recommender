from __future__ import annotations

"""
Açıklanabilirlik (Explainability) modülü.

İki ayrı ihtiyacı karşılar:

1) "Bu severity tahmini neden bu şekilde çıktı?"
   -> SHAP (TreeExplainer) ile RandomForest tabanlı MultiOutputRegressor'un
      her bir hedef (Acne/Dryness/...) için hangi kullanıcı özelliğinin ne kadar
      etkili olduğunu gösterir.

2) "Bu ürün bana neden önerildi?"
   -> Model-agnostik, ucuz bir açıklama: önerilen ürünün içeriklerinin,
      kullanıcının yüksek puan verdiği / profiline en yakın ürünlerle
      ortak olan bileşenlerini (ingredient overlap) gösterir. Bu yöntem
      hem LightFM hem content-based mod için çalışır çünkü ham metne
      (ingredients_tokens) dayanır, gömme (embedding) yöntemine bağımlı değildir.

SHAP kurulu değilse (requirements.txt'te opsiyonel), fonksiyonlar anlaşılır
bir ImportError fırlatır; app.py bunu yakalayıp kullanıcıya nazik bir mesaj gösterir.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional

from .concern import ConcernArtifacts


# ---------------------------------------------------------------------------
# 1) Severity tahmini için SHAP açıklaması
# ---------------------------------------------------------------------------

def explain_severity_prediction(
    art: ConcernArtifacts,
    profile: dict,
    top_n: int = 5,
) -> Dict[str, List[dict]]:
    """
    Her severity hedefi için en etkili top_n özelliği SHAP değerleriyle döndürür.

    Returns
    -------
    {
      "Acne_Severity": [{"feature": "Skin_Type_Oily", "shap_value": 0.42}, ...],
      ...
    }
    """
    try:
        import shap
    except Exception as e:
        raise ImportError(
            "shap yüklü değil. `pip install shap` ile kurup tekrar dene."
        ) from e

    X = pd.DataFrame([profile])[art.feature_cols].fillna("Unknown").astype(str)
    X_enc = art.ohe.transform(X)
    X_dense = np.asarray(X_enc.todense())
    # Her one-hot sütununun ait olduğu orijinal özellik (ör. Skin_Type)
    column_owner = np.repeat(np.arange(len(art.feature_cols)), [len(c) for c in art.ohe.categories_])
    feature_names = [f"{col}_{X.iloc[0][col]}" for col in art.feature_cols]

    explanations: Dict[str, List[dict]] = {}
    for target_idx, target_name in enumerate(art.target_cols):
        estimator = art.model.estimators_[target_idx]
        explainer = shap.TreeExplainer(estimator)
        shap_values = explainer.shap_values(X_dense)

        # shap_values shape: (1, n_features) for a single-output RandomForestRegressor
        vals = np.asarray(shap_values).reshape(-1)
        # Kullanıcının seçmediği kategoriler açıklamada görünmesin diye one-hot
        # sütunlarının katkıları orijinal özellik bazında toplanır.
        vals = np.bincount(column_owner, weights=vals, minlength=len(art.feature_cols))
        order = np.argsort(-np.abs(vals))[:top_n]
        explanations[target_name] = [
            {"feature": feature_names[i], "shap_value": float(vals[i])}
            for i in order
        ]
    return explanations


# ---------------------------------------------------------------------------
# 2) "Neden bu ürün önerildi?" - içerik örtüşmesi açıklaması
# ---------------------------------------------------------------------------

def explain_recommendation_by_ingredient_overlap(
    products: pd.DataFrame,
    colmap,
    recommended_product_id: int,
    reference_product_ids: List[int],
    top_n: int = 8,
) -> dict:
    """
    Önerilen ürünün, referans ürünlerle (kullanıcının geçmişte etkileşimde
    bulunduğu / cold-start'ta en benzer kullanıcının sevdiği ürünler)
    ortak bileşenlerini bulur.

    Returns
    -------
    {
      "shared_ingredients": [...],
      "shared_count": int,
      "recommended_brand": str,
    }
    """
    pid_col = colmap.product_id
    rec_row = products[products[pid_col].astype(int) == int(recommended_product_id)]
    if rec_row.empty or "ingredients_tokens" not in products.columns:
        return {"shared_ingredients": [], "shared_count": 0, "recommended_brand": None}

    rec_tokens = set(rec_row.iloc[0]["ingredients_tokens"])

    ref_rows = products[products[pid_col].astype(int).isin([int(p) for p in reference_product_ids])]
    ref_tokens: set = set()
    for toks in ref_rows.get("ingredients_tokens", []):
        ref_tokens.update(toks)

    shared = sorted(rec_tokens & ref_tokens)
    brand = rec_row.iloc[0]["Brand"] if "Brand" in rec_row.columns else None

    return {
        "shared_ingredients": shared[:top_n],
        "shared_count": len(shared),
        "recommended_brand": brand,
    }


def top_rated_items_for_user(
    interactions: pd.DataFrame,
    colmap,
    user_id: int,
    top_n: int = 10,
) -> List[int]:
    """Kullanıcının en yüksek puan verdiği ürünleri döndürür (rating yoksa en son etkileşimler)."""
    ucol, icol, rcol = colmap.user_id, colmap.product_id, colmap.rating
    sub = interactions[interactions[ucol].astype(int) == int(user_id)]
    if rcol and rcol in sub.columns:
        sub = sub.sort_values(rcol, ascending=False)
    return sub[icol].astype(int).head(top_n).tolist()
