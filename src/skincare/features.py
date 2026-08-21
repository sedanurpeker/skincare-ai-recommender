from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

EmbeddingMethod = Literal["tfidf", "word2vec", "sbert"]

def build_user_features(users: pd.DataFrame, colmap, min_freq: int = 1):
    cols = [c for c in [colmap.skin_type, colmap.skin_tone, colmap.climate, colmap.diet] if c]
    if not cols:
        raise ValueError("User özellik kolonları bulunamadı (skin type/tone/climate/diet).")
    X = users[cols].fillna("Unknown").astype(str)
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    user_feat = ohe.fit_transform(X)
    feat_names = ohe.get_feature_names_out(cols).tolist()
    return user_feat, feat_names, ohe, cols

def build_item_features(products: pd.DataFrame, ingredients_clean_col: str, method: EmbeddingMethod = "tfidf"):
    texts = products[ingredients_clean_col].fillna("").astype(str).tolist()

    if method == "tfidf":
        vec = TfidfVectorizer(
            min_df=1,
            max_df=0.95,
            ngram_range=(1,2),
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\- ]+\b",
        )
        X = vec.fit_transform(texts)
        feat_names = [f"tfidf:{t}" for t in vec.get_feature_names_out().tolist()]
        dense = X.toarray() if X.shape[1] <= 5000 else None
        return X, feat_names, vec, dense

    if method == "word2vec":
        try:
            from gensim.models import Word2Vec
        except Exception as e:
            raise ImportError("gensim yüklü değil. requirements.txt içindeki gensim'i kur.") from e

        tokens = [t.split() for t in texts]
        model = Word2Vec(sentences=tokens, vector_size=100, window=5, min_count=1, workers=2, sg=1)
        emb = []
        for tok in tokens:
            vecs = [model.wv[w] for w in tok if w in model.wv]
            if vecs:
                emb.append(np.mean(vecs, axis=0))
            else:
                emb.append(np.zeros(model.vector_size))
        emb = np.vstack(emb)
        # LightFM item_features wants sparse; we can feed dense via csr_matrix
        from scipy.sparse import csr_matrix
        X = csr_matrix(emb)
        feat_names = [f"w2v:{i}" for i in range(emb.shape[1])]
        return X, feat_names, None, emb

    if method == "sbert":
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as e:
            raise ImportError("sentence-transformers yüklü değil. requirements.txt içindeki sentence-transformers'ı kur.") from e

        model = SentenceTransformer("all-MiniLM-L6-v2")
        emb = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        from scipy.sparse import csr_matrix
        X = csr_matrix(emb)
        feat_names = [f"sbert:{i}" for i in range(emb.shape[1])]
        return X, feat_names, None, emb

    raise ValueError(f"Unknown embedding method: {method}")

