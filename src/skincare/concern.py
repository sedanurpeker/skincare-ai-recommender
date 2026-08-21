from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder

@dataclass
class ConcernArtifacts:
    model: MultiOutputRegressor
    feature_cols: list[str]
    target_cols: list[str]
    ohe: OneHotEncoder

def train_severity_regressor(users: pd.DataFrame, colmap, random_state: int = 42) -> tuple[ConcernArtifacts, pd.DataFrame]:
    targets = colmap.severity_cols
    if not targets:
        raise ValueError("Severity kolonları bulunamadı (örn: Acne_Severity).")

    feat_cols = [c for c in [colmap.skin_type, colmap.skin_tone, colmap.climate, colmap.diet] if c]
    X_cat = users[feat_cols].fillna("Unknown").astype(str)
    y = users[targets].fillna(0.0).astype(float)

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    X = ohe.fit_transform(X_cat)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)

    base = RandomForestRegressor(
        n_estimators=300,
        random_state=random_state,
        n_jobs=-1,
        max_depth=None,
    )
    model = MultiOutputRegressor(base)
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    report = []
    for i, t in enumerate(targets):
        mae = mean_absolute_error(y_test.iloc[:, i], pred[:, i])
        r2 = r2_score(y_test.iloc[:, i], pred[:, i])
        report.append({"target": t, "MAE": float(mae), "R2": float(r2)})
    report_df = pd.DataFrame(report).sort_values("MAE")

    art = ConcernArtifacts(model=model, feature_cols=feat_cols, target_cols=targets, ohe=ohe)
    return art, report_df

def predict_severity(art: ConcernArtifacts, profile: dict) -> dict:
    X = pd.DataFrame([profile])[art.feature_cols].fillna("Unknown").astype(str)
    X_enc = art.ohe.transform(X)
    pred = art.model.predict(X_enc)[0]
    return {t: float(v) for t, v in zip(art.target_cols, pred)}
