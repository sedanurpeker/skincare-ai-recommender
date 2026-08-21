from __future__ import annotations

"""
Recommender module.

- LightFM hibrit öneri için iyi ama Windows + Python 3.12'de çoğu zaman wheel olmadığı için
  kurulumu sorunlu olabiliyor.
- Bu dosya LightFM yoksa KESİNLİKLE çökmez; otomatik olarak content-based (cosine similarity)
  fallback recommender'a geçer.

Public functions:
  - build_recommender(...)
  - recommend_for_existing_user(...)
  - cold_start_recommend(...)
  - make_score_fn(...)               -> evaluation.py ile birlikte kullanılan closure üretici

Cold-start notu (önemli):
  Bu projede `user_features` matrisi, LightFM Dataset'in otomatik ürettiği "identity"
  (kullanıcı kimliği) sütunları DEĞİL, yalnızca demografik/klinik öznitelik (skin type,
  skin tone, climate, diet) OHE sütunlarıdır (bkz. features.build_user_features).
  Bu sayede LightFM modeli kullanıcı temsilini SADECE bu özniteliklerin ağırlıklı
  toplamından öğrenir; kimlik bazlı ezber (memorization) yoktur. Bu da gerçek,
  "hiç görülmemiş kullanıcı" için feature-tabanlı (content-based) bir tahmin
  yapmayı mümkün kılar: `model.predict()` çağrısına eğitimde kullanılmayan yeni
  bir 1-satırlık user_features matrisi verip doğrudan skor alabiliriz. Önceki
  sürümde bunun yerine "en benzer TEK kullanıcıyı bul, onun geçmişini kopyala"
  şeklinde bir yama vardı; bu hem LightFM'in asıl gücünü kullanmıyordu hem de
  tek komşuya aşırı duyarlıydı.
"""

import importlib.util
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack
from sklearn.metrics.pairwise import cosine_similarity


# ------------------------------
# LightFM: truly optional import
# ------------------------------
_HAS_LIGHTFM = False
LightFM = None  # type: ignore
Dataset = None  # type: ignore

if importlib.util.find_spec("lightfm") is not None:
    try:
        from lightfm import LightFM  # type: ignore
        from lightfm.data import Dataset  # type: ignore
        _HAS_LIGHTFM = True
    except Exception:
        _HAS_LIGHTFM = False
        LightFM = None  # type: ignore
        Dataset = None  # type: ignore


def has_lightfm() -> bool:
    return _HAS_LIGHTFM


@dataclass
class RecommenderArtifacts:
    mode: str  # "lightfm" or "content"

    # --- shared mappings
    user_id_map: Dict[int, int]
    item_id_map: Dict[int, int]
    inv_user_id_map: Dict[int, int]
    inv_item_id_map: Dict[int, int]

    # --- lightfm mode
    model: Optional[object] = None
    dataset: Optional[object] = None


def _build_basic_id_maps(users: pd.DataFrame, products: pd.DataFrame, colmap):
    user_ids = users[colmap.user_id].astype(int).unique().tolist()
    item_ids = products[colmap.product_id].astype(int).unique().tolist()
    user_id_map = {uid: i for i, uid in enumerate(user_ids)}
    item_id_map = {pid: i for i, pid in enumerate(item_ids)}
    inv_user_id_map = {i: uid for uid, i in user_id_map.items()}
    inv_item_id_map = {i: pid for pid, i in item_id_map.items()}
    return user_id_map, item_id_map, inv_user_id_map, inv_item_id_map


def _build_interactions_matrix(
    interactions: pd.DataFrame,
    user_id_map: Dict[int, int],
    item_id_map: Dict[int, int],
    colmap,
) -> csr_matrix:
    ucol = colmap.user_id
    icol = colmap.product_id
    rcol = colmap.rating

    cols = [ucol, icol]
    if rcol and rcol in interactions.columns:
        cols.append(rcol)

    df = interactions[cols].dropna()
    uidx = df[ucol].astype(int).map(user_id_map)
    iidx = df[icol].astype(int).map(item_id_map)

    mask = uidx.notna() & iidx.notna()
    uidx = uidx[mask].astype(int).to_numpy()
    iidx = iidx[mask].astype(int).to_numpy()

    if rcol and rcol in df.columns:
        vals = df.loc[mask, rcol].astype(float).clip(lower=0.0).to_numpy()
    else:
        vals = np.ones(len(uidx), dtype=np.float32)

    mat = csr_matrix(
        (vals, (uidx, iidx)),
        shape=(len(user_id_map), len(item_id_map)),
        dtype=np.float32,
    )
    return mat


# ------------------------------
# LightFM path (only if available)
# ------------------------------
def _build_lightfm_dataset(
    users: pd.DataFrame,
    products: pd.DataFrame,
    colmap,
    user_feature_names: list[str],
    item_feature_names: list[str],
):
    assert Dataset is not None
    ds = Dataset()
    ds.fit(
        users=users[colmap.user_id].astype(int).tolist(),
        items=products[colmap.product_id].astype(int).tolist(),
        user_features=user_feature_names,
        item_features=item_feature_names,
    )
    return ds


def _lightfm_build_interactions(ds, interactions: pd.DataFrame, colmap) -> Tuple[csr_matrix, Optional[csr_matrix]]:
    user_col = colmap.user_id
    item_col = colmap.product_id
    rcol = colmap.rating

    tuples = list(zip(interactions[user_col].astype(int), interactions[item_col].astype(int)))

    if rcol and rcol in interactions.columns:
        weights = interactions[rcol].astype(float).clip(lower=0).tolist()
        inter, w = ds.build_interactions(((u, i, 1.0) for (u, i) in tuples), weights=weights)
        return inter.tocsr(), w.tocsr()

    inter, w = ds.build_interactions(((u, i, 1.0) for (u, i) in tuples))
    return inter.tocsr(), None


def _train_lightfm(
    interactions_mat: csr_matrix,
    user_features: csr_matrix,
    item_features: csr_matrix,
    no_components: int = 64,
    loss: str = "warp",
    random_state: int = 42,
    epochs: int = 15,
):
    assert LightFM is not None
    model = LightFM(no_components=no_components, loss=loss, random_state=random_state)
    model.fit(
        interactions_mat,
        user_features=user_features,
        item_features=item_features,
        epochs=epochs,
        num_threads=4,
        verbose=False,
    )
    return model


def _lightfm_build_id_maps(ds):
    uid_map, iid_map, _, _ = ds.mapping()
    inv_uid = {v: k for k, v in uid_map.items()}
    inv_iid = {v: k for k, v in iid_map.items()}
    return uid_map, iid_map, inv_uid, inv_iid


# ------------------------------
# Public API
# ------------------------------
def build_recommender(
    users: pd.DataFrame,
    products: pd.DataFrame,
    interactions: pd.DataFrame,
    colmap,
    user_features: csr_matrix,
    user_feature_names: list[str],
    item_features: csr_matrix,
    item_feature_names: list[str],
    no_components: int = 64,
    loss: str = "warp",
    epochs: int = 15,
) -> tuple[RecommenderArtifacts, csr_matrix]:
    """
    Build recommender artifacts + return interactions matrix (CSR).

    - LightFM varsa -> hybrid LightFM.
    - LightFM yoksa -> content-based fallback (cosine similarity on item_features).

    NOT: user_features / item_features burada `features.py`'de üretilen matrislerdir
    ve `users`/`products` DataFrame satır sırasıyla hizalıdır (ID mapping'e göre DEĞİL).
    Bu yüzden `_build_lightfm_dataset` içindeki `users[...].tolist()` / `products[...].tolist()`
    çağrıları da aynı DataFrame'lerin aynı satır sırasını kullanır; sıralama bozulursa
    (örn. dataframe filtrelenip yeniden indekslenirse) hizalama kayar. Bu nedenle
    features üretimi ve dataset fit işlemi HER ZAMAN aynı, filtrelenmemiş users/products
    DataFrame'i üzerinden yapılmalıdır.
    """

    if _HAS_LIGHTFM:
        ds = _build_lightfm_dataset(users, products, colmap, user_feature_names, item_feature_names)
        inter_mat, _ = _lightfm_build_interactions(ds, interactions, colmap)
        model = _train_lightfm(inter_mat, user_features, item_features, no_components=no_components, loss=loss, epochs=epochs)
        uid_map, iid_map, inv_uid, inv_iid = _lightfm_build_id_maps(ds)

        art = RecommenderArtifacts(
            mode="lightfm",
            model=model,
            dataset=ds,
            user_id_map=uid_map,
            item_id_map=iid_map,
            inv_user_id_map=inv_uid,
            inv_item_id_map=inv_iid,
        )
        return art, inter_mat

    # --- fallback: no LightFM
    user_id_map, item_id_map, inv_user_id_map, inv_item_id_map = _build_basic_id_maps(users, products, colmap)
    inter_mat = _build_interactions_matrix(interactions, user_id_map, item_id_map, colmap)

    art = RecommenderArtifacts(
        mode="content",
        user_id_map=user_id_map,
        item_id_map=item_id_map,
        inv_user_id_map=inv_user_id_map,
        inv_item_id_map=inv_item_id_map,
    )
    return art, inter_mat


def _content_scores_for_user(uidx: int, interactions_mat: csr_matrix, item_features: csr_matrix) -> np.ndarray:
    row = interactions_mat[uidx]
    if row.nnz == 0:
        return np.asarray(interactions_mat.sum(axis=0)).ravel()
    uvec = row.dot(item_features)
    return cosine_similarity(uvec, item_features).ravel()


def make_score_fn(
    art: RecommenderArtifacts,
    user_features: csr_matrix,
    item_features: csr_matrix,
    interactions_mat: csr_matrix,
) -> Callable[[int], np.ndarray]:
    """
    evaluation.py'nin beklediği `score_fn(user_internal_idx) -> scores` imzasında
    bir closure üretir. Böylece değerlendirme kodu LightFM/content ayrımını bilmek
    zorunda kalmaz.
    """
    if art.mode == "lightfm":
        if not _HAS_LIGHTFM or art.model is None:
            raise RuntimeError("LightFM modu seçili ama LightFM yüklenmemiş görünüyor.")
        n_items = len(art.item_id_map)
        item_ids = np.arange(n_items)

        def _score(uidx: int) -> np.ndarray:
            return art.model.predict(uidx, item_ids, user_features=user_features, item_features=item_features)

        return _score

    def _score_content(uidx: int) -> np.ndarray:
        return _content_scores_for_user(uidx, interactions_mat, item_features)

    return _score_content


def recommend_for_existing_user(
    art: RecommenderArtifacts,
    user_id: int,
    user_features: csr_matrix,
    item_features: csr_matrix,
    interactions_mat: csr_matrix,
    k: int = 10,
) -> list[tuple[int, float]]:
    """Return [(Product_ID, score), ...]."""

    if user_id not in art.user_id_map:
        raise ValueError("User id dataset içinde bulunamadı.")
    uidx = art.user_id_map[int(user_id)]

    score_fn = make_score_fn(art, user_features, item_features, interactions_mat)
    scores = np.asarray(score_fn(uidx), dtype=np.float32)

    # exclude seen items
    seen = interactions_mat[uidx].indices
    if len(seen):
        scores[seen] = -np.inf

    k = min(k, len(scores))
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]
    return [(art.inv_item_id_map[i], float(scores[i])) for i in top]


def _true_lightfm_cold_start(
    art: RecommenderArtifacts,
    new_user_feat: csr_matrix,
    item_features: csr_matrix,
    k: int,
) -> list[tuple[int, float]]:
    """
    Gerçek feature-tabanlı LightFM cold-start: eğitimde hiç görülmemiş bir kullanıcı için,
    sadece demografik/klinik özniteliklerinden oluşan 1-satırlık bir user_features matrisi
    ile doğrudan skor üretir (bkz. modül docstring'i).
    """
    n_items = len(art.item_id_map)
    item_ids = np.arange(n_items)
    # user id'yi 0 veriyoruz; user_features tek satır olduğu için model bu satırı kullanır.
    scores = art.model.predict(0, item_ids, user_features=new_user_feat, item_features=item_features)
    scores = np.asarray(scores, dtype=np.float32)
    k = min(k, len(scores))
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]
    return [(art.inv_item_id_map[i], float(scores[i])) for i in top]


def cold_start_recommend(
    users: pd.DataFrame,
    colmap,
    art: RecommenderArtifacts,
    new_user_profile: dict,
    user_ohe,
    user_ohe_cols: list[str],
    user_features: csr_matrix,
    item_features: csr_matrix,
    interactions_mat: csr_matrix,
    k: int = 10,
    n_neighbors: int = 5,
):
    """
    Cold-start (hiç etkileşimi olmayan yeni kullanıcı) için öneri üretir.

    - LightFM modunda: yeni kullanıcının profilini OHE'ye çevirip DOĞRUDAN
      `model.predict()`'e feature olarak veririz (bkz. `_true_lightfm_cold_start`).
      Bu, LightFM'in "feature'lardan genelleme" gücünü gerçekten kullanır.
    - Content-based fallback modunda: en yakın N komşu kullanıcının etkileşim
      profillerinin ortalaması alınarak (tek komşuya aşırı duyarlılığı azaltmak için)
      bir "sanal kullanıcı" vektörü oluşturulur ve buna göre item benzerliği hesaplanır.

    Returns
    -------
    (reference_user_id, similarity, recs)
        reference_user_id: en benzer kullanıcı (bilgi/açıklama amaçlı; LightFM modunda
        doğrudan tahmine katılmaz, sadece raporlama içindir)
        similarity: en benzer kullanıcıyla olan cosine benzerliği
        recs: [(Product_ID, score), ...]
    """
    X_new = pd.DataFrame([new_user_profile])[user_ohe_cols].fillna("Unknown").astype(str)
    new_feat = user_ohe.transform(X_new)

    sims = cosine_similarity(new_feat, user_features).ravel()
    best_idx = int(np.argmax(sims))
    best_user_id = art.inv_user_id_map[best_idx]
    best_sim = float(sims[best_idx])

    if art.mode == "lightfm":
        if not _HAS_LIGHTFM or art.model is None:
            raise RuntimeError("LightFM modu seçili ama LightFM yüklenmemiş görünüyor.")
        recs = _true_lightfm_cold_start(art, new_feat, item_features, k=k)
        return best_user_id, best_sim, recs

    # --- content-based fallback: en yakın N komşunun ortalama profili
    n_neighbors = max(1, min(n_neighbors, len(sims)))
    neighbor_idx = np.argsort(-sims)[:n_neighbors]
    neighbor_scores = []
    for nidx in neighbor_idx:
        row = interactions_mat[nidx]
        if row.nnz == 0:
            continue
        uvec = row.dot(item_features)
        neighbor_scores.append(cosine_similarity(uvec, item_features).ravel())

    if neighbor_scores:
        scores = np.mean(neighbor_scores, axis=0)
    else:
        # hiçbir komşunun geçmişi yoksa popülerlik fallback
        scores = np.asarray(interactions_mat.sum(axis=0)).ravel()

    scores = np.asarray(scores, dtype=np.float32)
    k = min(k, len(scores))
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]
    recs = [(art.inv_item_id_map[i], float(scores[i])) for i in top]
    return best_user_id, best_sim, recs
