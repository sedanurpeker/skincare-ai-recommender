from __future__ import annotations
import re
import pandas as pd

_NON_ALNUM = re.compile(r"[^a-z0-9\s,;|/\-]+", re.IGNORECASE)

def clean_ingredients(text: str) -> str:
    if pd.isna(text):
        return ""
    t = str(text).lower().strip()
    # dataset uses underscores in tokens -> make it readable
    t = t.replace("_", " ")
    # normalize separators to comma
    t = t.replace("|", ",").replace(";", ",").replace("/", ",")
    t = _NON_ALNUM.sub(" ", t)
    # collapse whitespace
    t = re.sub(r"\s+", " ", t).strip()
    return t

def tokenize_ingredients(clean_text: str) -> list[str]:
    if not clean_text:
        return []
    # split by comma first; if no commas, split by spaces
    parts = [p.strip() for p in clean_text.split(",") if p.strip()]
    tokens = []
    for p in parts:
        # keep multiword ingredients as joined token
        p = re.sub(r"\s+", " ", p).strip()
        if not p:
            continue
        tokens.append(p)
    if not tokens:
        tokens = [t for t in clean_text.split() if t]
    return tokens

def add_clean_columns(products: pd.DataFrame, ingredients_col: str) -> pd.DataFrame:
    out = products.copy()
    out["ingredients_clean"] = out[ingredients_col].apply(clean_ingredients)
    out["ingredients_tokens"] = out["ingredients_clean"].apply(tokenize_ingredients)
    return out
