from __future__ import annotations

import pandas as pd
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

@dataclass
class ColumnMap:
    user_id: str
    product_id: str
    rating: Optional[str]
    ingredients: str

    # users features
    skin_type: Optional[str]
    skin_tone: Optional[str]
    climate: Optional[str]
    diet: Optional[str]

    # severity targets
    severity_cols: List[str]

def _find_col(cols: List[str], candidates: List[str]) -> Optional[str]:
    cols_lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    # contains match
    for cand in candidates:
        for c in cols:
            if cand.lower() in c.lower():
                return c
    return None

def detect_columns(users: pd.DataFrame, products: pd.DataFrame, interactions: pd.DataFrame) -> ColumnMap:
    ucols = users.columns.tolist()
    pcols = products.columns.tolist()
    icols = interactions.columns.tolist()

    user_id = _find_col(ucols, ["user_id", "userid", "user"])
    product_id_u = None

    product_id = _find_col(pcols, ["product_id", "productid", "item_id", "itemid", "item"])
    ingredients = _find_col(pcols, ["ingredients", "ingredient_list", "inci", "composition"])

    if user_id is None:
        raise ValueError(f"users.csv içinde user id kolonu bulunamadı. Kolonlar: {ucols}")
    if product_id is None:
        raise ValueError(f"products.csv içinde product id kolonu bulunamadı. Kolonlar: {pcols}")
    if ingredients is None:
        raise ValueError(f"products.csv içinde ingredients kolonu bulunamadı. Kolonlar: {pcols}")

    # interactions
    i_user = _find_col(icols, [user_id, "user_id", "userid", "user"])
    i_product = _find_col(icols, [product_id, "product_id", "productid", "item_id", "item"])
    rating = _find_col(icols, ["rating", "user_rating", "score", "interaction", "value"])

    if i_user is None or i_product is None:
        raise ValueError(f"interactions.csv içinde user/product kolonları bulunamadı. Kolonlar: {icols}")

    # user categorical
    skin_type = _find_col(ucols, ["skin_type", "skintype"])
    skin_tone = _find_col(ucols, ["skin_tone", "skintone", "tone"])
    climate = _find_col(ucols, ["climate", "weather"])
    diet = _find_col(ucols, ["diet", "nutrition"])

    # severity columns (numeric targets)
    severity_cols = [c for c in ucols if c.lower().endswith("_severity") or "severity" in c.lower()]
    # keep deterministic order
    severity_cols = sorted(severity_cols)

    return ColumnMap(
        user_id=user_id,
        product_id=product_id,
        rating=rating,
        ingredients=ingredients,
        skin_type=skin_type,
        skin_tone=skin_tone,
        climate=climate,
        diet=diet,
        severity_cols=severity_cols,
    )

def load_data(data_dir: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, ColumnMap]:
    data_dir = Path(data_dir)
    users = pd.read_csv(data_dir / "users.csv")
    products = pd.read_csv(data_dir / "products.csv")
    interactions = pd.read_csv(data_dir / "interactions.csv")
    colmap = detect_columns(users, products, interactions)
    return users, products, interactions, colmap
