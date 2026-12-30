from __future__ import annotations

"""
Bias / Fairness (adalet) modülü.

İki farklı bias sorusunu ayrı ayrı ele alır, çünkü ikisi de farklı şeyler ölçer:

1) Model hata dengesi (performance parity):
   Severity regresyon modelinin hatası (MAE) farklı gruplar (Skin_Tone, Budget_Level)
   arasında dengeli mi? Bir grup sistematik olarak daha kötü tahmin mi alıyor?

2) Öneri maruziyeti (exposure / recommendation fairness):
   Farklı gruplara önerilen ürünlerin ortalama fiyatı, marka çeşitliliği ve
   içerik çeşitliliği birbirine yakın mı? Örneğin belirli bir bütçe grubuna
   sistematik olarak daha az çeşitli ya da hep aynı markadan ürün mü öneriliyor?

Bu ikisi birbirinden bağımsızdır: bir model hatada dengeli olsa bile,
önerilerinde dengesiz (örn. bir gruba hep pahalı ürün önerme) olabilir.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from sklearn.metrics import mean_absolute_error

from .i18n import value_label


# ---------------------------------------------------------------------------
# 1) Performans (hata) dengesi
# ---------------------------------------------------------------------------

def bias_report_by_group(
    users: pd.DataFrame,
    colmap,
    concern_art,
    group_col: str,
    min_n: int = 100,
) -> pd.DataFrame:
    """
    Verilen group_col'a (örn. Skin_Tone, Budget_Level) göre severity
    regresyon modelinin MAE'sini gruplar arasında karşılaştırır.
    """
    if not group_col or group_col not in users.columns:
        return pd.DataFrame()

    targets = concern_art.target_cols
    feat_cols = concern_art.feature_cols

    groups = users[group_col].fillna("Unknown").astype(str)
    out = []
    for g, idx in groups.groupby(groups).groups.items():
        if len(idx) < min_n:
            continue
        sub = users.loc[idx]
        X = sub[feat_cols].fillna("Unknown").astype(str)
        X_enc = concern_art.ohe.transform(X)
        y_true = sub[targets].fillna(0.0).astype(float).values
        y_pred = concern_art.model.predict(X_enc)

        maes = np.mean(np.abs(y_true - y_pred), axis=0)
        out.append({
            group_col: g,
            "n": len(idx),
            "MAE_mean": float(np.mean(maes)),
            **{f"MAE_{t}": float(mae) for t, mae in zip(targets, maes)}
        })

    df = pd.DataFrame(out).sort_values("MAE_mean")
    if not df.empty:
        spread = df["MAE_mean"].max() - df["MAE_mean"].min()
        df.attrs["mae_spread"] = float(spread)
    return df


def bias_report_by_skin_tone(users: pd.DataFrame, colmap, concern_art, min_n: int = 200) -> pd.DataFrame:
    """Geriye dönük uyumluluk için korunan eski isim; yeni genel fonksiyona yönlendirir."""
    return bias_report_by_group(users, colmap, concern_art, group_col=colmap.skin_tone, min_n=min_n)


# ---------------------------------------------------------------------------
# 2) Öneri maruziyeti (exposure) dengesi
# ---------------------------------------------------------------------------

def recommendation_exposure_by_group(
    recs_by_user: Dict[int, List[int]],
    users: pd.DataFrame,
    products: pd.DataFrame,
    colmap,
    group_col: str,
    min_n_users: int = 20,
) -> pd.DataFrame:
    """
    Kullanıcı grubuna göre önerilen ürünlerin ortalama fiyatını, benzersiz
    marka sayısını ve benzersiz ürün sayısını karşılaştırır.

    Parameters
    ----------
    recs_by_user : {user_id: [product_id, ...]} - her kullanıcı için üretilmiş öneri listesi
    group_col : örn. colmap.skin_tone veya "Budget_Level"
    """
    if not group_col or group_col not in users.columns:
        return pd.DataFrame()

    pid_col = colmap.product_id
    ucol = colmap.user_id

    price_map = None
    if "Price" in products.columns:
        price_map = dict(zip(products[pid_col].astype(int), products["Price"].astype(float)))
    brand_map = None
    if "Brand" in products.columns:
        brand_map = dict(zip(products[pid_col].astype(int), products["Brand"].astype(str)))

    user_group = dict(zip(users[ucol].astype(int), users[group_col].fillna("Unknown").astype(str)))

    rows_by_group: Dict[str, dict] = {}
    for uid, item_list in recs_by_user.items():
        g = user_group.get(int(uid), "Unknown")
        acc = rows_by_group.setdefault(g, {"n_users": 0, "prices": [], "brands": set(), "items": set()})
        acc["n_users"] += 1
        for pid in item_list:
            pid = int(pid)
            acc["items"].add(pid)
            if price_map is not None and pid in price_map:
                acc["prices"].append(price_map[pid])
            if brand_map is not None and pid in brand_map:
                acc["brands"].add(brand_map[pid])

    out = []
    for g, acc in rows_by_group.items():
        if acc["n_users"] < min_n_users:
            continue
        out.append({
            group_col: g,
            "n_users": acc["n_users"],
            "avg_recommended_price": float(np.mean(acc["prices"])) if acc["prices"] else None,
            "unique_brands_recommended": len(acc["brands"]),
            "unique_items_recommended": len(acc["items"]),
        })

    df = pd.DataFrame(out)
    if not df.empty and "avg_recommended_price" in df.columns:
        df = df.sort_values("avg_recommended_price")
    return df


def fairness_summary(mae_report: pd.DataFrame, exposure_report: pd.DataFrame, price_gap_threshold: float = 0.15) -> str:
    """
    İki raporu okuyup insan-okur bir özet üretir (app.py'de doğrudan gösterilebilir).
    """
    lines = []
    if mae_report is not None and not mae_report.empty and len(mae_report) > 1:
        spread = mae_report["MAE_mean"].max() - mae_report["MAE_mean"].min()
        worst = mae_report.iloc[-1]
        best = mae_report.iloc[0]
        lines.append(
            f"Model hatası (MAE) gruplar arasında {spread:.3f} birim fark gösteriyor "
            f"(en iyi: {value_label(best.iloc[0])}, en kötü: {value_label(worst.iloc[0])})."
        )
    if exposure_report is not None and not exposure_report.empty and "avg_recommended_price" in exposure_report.columns:
        prices = exposure_report["avg_recommended_price"].dropna()
        if len(prices) > 1 and prices.min() > 0:
            rel_gap = (prices.max() - prices.min()) / prices.min()
            flag = "dikkat çekici" if rel_gap > price_gap_threshold else "kabul edilebilir"
            lines.append(
                f"Gruplara önerilen ürünlerin ortalama fiyatı arasında %{rel_gap*100:.1f} "
                f"göreli fark var ({flag})."
            )
    if not lines:
        return "Yeterli veri yok; bias özeti üretilemedi."
    return " ".join(lines)
