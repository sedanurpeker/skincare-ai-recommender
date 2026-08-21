from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.manifold import TSNE

def reduce_to_2d(emb: np.ndarray, method: str = "tsne", random_state: int = 42) -> np.ndarray:
    if emb is None:
        raise ValueError("Embedding yok. Önce embedding üretmelisin.")
    if method == "umap":
        try:
            import umap
        except Exception:
            method = "tsne"
    if method == "umap":
        reducer = umap.UMAP(n_components=2, random_state=random_state)
        return reducer.fit_transform(emb)
    # tsne
    tsne = TSNE(n_components=2, random_state=random_state, init="pca", learning_rate="auto", perplexity=30)
    return tsne.fit_transform(emb)
