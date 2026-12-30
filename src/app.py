from __future__ import annotations

import os
from importlib.util import find_spec
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from skincare.data import load_data
from skincare.preprocess import add_clean_columns
from skincare.recommender import (
    recommend_for_existing_user,
    cold_start_recommend,
    make_score_fn,
    has_lightfm,
)
from skincare.concern import predict_severity
from skincare.bias import bias_report_by_group, recommendation_exposure_by_group, fairness_summary
from skincare.viz import reduce_to_2d
from skincare.evaluation import (
    DEFAULT_POSITIVE_RATING_THRESHOLD,
    RECOMMENDED_EVAL_TEST_SIZE,
    evaluate_recommender,
    popularity_ranking,
    results_to_dataframe,
)
from skincare.explainability import (
    explain_severity_prediction,
    explain_recommendation_by_ingredient_overlap,
    top_rated_items_for_user,
)
from skincare.i18n import column_label, sort_values, value_label
from skincare.infrastructure.model_loader import (
    load_all_artifacts,
    train_eval_recommender as infra_train_eval_recommender,
)
from skincare.ui.routine import report as routine_report
from skincare.utils.logging_config import setup_logging

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"

logger = setup_logging(ART_DIR)

st.set_page_config(page_title="Cilt Bakımı AI", layout="wide")


# =============================================================================
# TASARIM / STYLE
# =============================================================================

PALETTE = {
    "bg": "#F6F4EE",
    "surface": "#FFFFFF",
    "primary": "#2F6B58",
    "primary_dark": "#1F4A3D",
    "primary_light": "#DCEAE2",
    "accent": "#FF8A5B",
    "accent_light": "#FFE4D6",
    "text": "#22302B",
    "text_muted": "#6B7A73",
    "success": "#3F9463",
    "warning": "#E3A857",
    "danger": "#E15252",
}


def inject_css():
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,700&family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
        color: {PALETTE['text']};
    }}
    .stApp {{
        background: {PALETTE['bg']};
    }}
    h1, h2, h3 {{
        font-family: 'Fraunces', serif !important;
        color: {PALETTE['primary_dark']};
    }}

    /* Hero */
    .hero {{
        background: linear-gradient(120deg, {PALETTE['primary']} 0%, {PALETTE['primary_dark']} 100%);
        border-radius: 20px;
        padding: 28px 34px;
        margin-bottom: 18px;
        color: white;
    }}
    .hero h1 {{
        color: white !important;
        margin: 0 0 6px 0;
        font-size: 2rem;
    }}
    .hero p {{
        color: #EAF3EE;
        margin: 0;
        font-size: 1.02rem;
    }}

    /* Step cards */
    .step-card {{
        background: {PALETTE['surface']};
        border-radius: 16px;
        padding: 16px 18px;
        height: 100%;
        border: 1px solid #EAE6DB;
        box-shadow: 0 1px 3px rgba(0,0,0,0.03);
    }}
    .step-num {{
        display: inline-block;
        background: {PALETTE['accent']};
        color: white;
        font-weight: 700;
        border-radius: 50%;
        width: 26px; height: 26px;
        text-align: center;
        line-height: 26px;
        font-size: 0.85rem;
        margin-bottom: 8px;
    }}
    .step-title {{
        font-weight: 700;
        font-size: 1.0rem;
        margin-bottom: 4px;
        color: {PALETTE['primary_dark']};
    }}
    .step-desc {{
        font-size: 0.88rem;
        color: {PALETTE['text_muted']};
    }}

    /* Section intro chip */
    .section-chip {{
        display: inline-block;
        background: {PALETTE['primary_light']};
        color: {PALETTE['primary_dark']};
        padding: 3px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 8px;
        letter-spacing: 0.02em;
    }}
    .section-desc {{
        color: {PALETTE['text_muted']};
        font-size: 0.92rem;
        margin-bottom: 14px;
    }}

    /* Badges */
    .badge {{
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
    }}
    .badge-green {{ background: #E1F3E7; color: {PALETTE['success']}; }}
    .badge-amber {{ background: #FBEEDA; color: {PALETTE['warning']}; }}
    .badge-red   {{ background: #FBE3E1; color: {PALETTE['danger']}; }}
    .badge-gray  {{ background: #EDEBE3; color: {PALETTE['text_muted']}; }}

    /* Gauge bar */
    .gauge-row {{ margin-bottom: 10px; }}
    .gauge-label {{
        display: flex; justify-content: space-between;
        font-size: 0.85rem; font-weight: 600; margin-bottom: 3px;
        color: {PALETTE['text']};
    }}
    .gauge-track {{
        background: #EDEAE1;
        border-radius: 999px;
        height: 10px;
        width: 100%;
        overflow: hidden;
    }}
    .gauge-fill {{
        height: 100%;
        border-radius: 999px;
    }}

    /* Cards */
    .info-card {{
        background: {PALETTE['surface']};
        border-radius: 14px;
        padding: 14px 18px;
        border: 1px solid #EAE6DB;
        margin-bottom: 10px;
    }}

    /* Tabs */
    button[data-baseweb="tab"] {{
        font-weight: 600;
        font-size: 0.95rem;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        color: {PALETTE['primary_dark']} !important;
    }}

    /* Buttons */
    .stButton > button {{
        background: {PALETTE['accent']};
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.5em 1.2em;
    }}
    .stButton > button:hover {{
        background: {PALETTE['primary']};
        color: white;
    }}

    /* Metric cards */
    div[data-testid="stMetric"] {{
        background: {PALETTE['surface']};
        border: 1px solid #EAE6DB;
        border-radius: 14px;
        padding: 10px 14px;
    }}
    </style>
    """, unsafe_allow_html=True)


def available_embedding_methods() -> list[str]:
    """Yalnızca kütüphanesi kurulu olan içerik analiz yöntemlerini döndürür."""
    methods = ["tfidf"]
    if find_spec("gensim"):
        methods.append("word2vec")
    if find_spec("sentence_transformers"):
        methods.append("sbert")
    return methods


def section_intro(chip: str, description: str):
    st.markdown(f"""
    <div class="section-chip">{chip}</div>
    <div class="section-desc">{description}</div>
    """, unsafe_allow_html=True)


def severity_color(value: float, max_value: float = 10.0) -> str:
    ratio = min(max(value / max_value, 0), 1)
    if ratio < 0.33:
        return PALETTE["success"]
    if ratio < 0.66:
        return PALETTE["warning"]
    return PALETTE["danger"]


def render_severity_gauges(pred: dict, max_value: float = 10.0):
    html = ""
    for label, value in pred.items():
        pretty = column_label(label)
        ratio = min(max(value / max_value, 0), 1) * 100
        color = severity_color(value, max_value)
        html += f"""
        <div class="gauge-row">
            <div class="gauge-label"><span>{pretty}</span><span>{value:.2f} / {max_value:.0f}</span></div>
            <div class="gauge-track"><div class="gauge-fill" style="width:{ratio:.1f}%; background:{color};"></div></div>
        </div>
        """
    st.markdown(html, unsafe_allow_html=True)


def badge(text: str, kind: str = "gray"):
    st.markdown(f'<span class="badge badge-{kind}">{text}</span>', unsafe_allow_html=True)


# =============================================================================
# VERİ & MODEL YÜKLEME
# =============================================================================

@st.cache_data(show_spinner=False)
def load_all():
    users, products, interactions, colmap = load_data(DATA_DIR)
    products = add_clean_columns(products, colmap.ingredients)
    return users, products, interactions, colmap


def train_or_load_models(users, products, interactions, colmap, embedding_method: str):
    """Thin Streamlit-caching wrapper around `infrastructure.model_loader`.

    Behavior is unchanged from the previous inline implementation; the
    actual train-or-load/caching logic now lives in
    `skincare.infrastructure.model_loader.load_all_artifacts` so it can be
    reused outside Streamlit (see docs/adr/0001-domain-layer.md).
    """
    artifacts = load_all_artifacts(
        users, products, interactions, colmap, embedding_method,
        artifacts_dir=ART_DIR, data_dir=DATA_DIR,
    )
    return artifacts.bundle, artifacts.recommender, artifacts.concern, artifacts.concern_report


@st.cache_resource(show_spinner=False)
def train_eval_recommender(_users, _products, _interactions, _colmap, embedding_method: str,
                            test_size: float, min_interactions: int, random_state: int):
    """Thin Streamlit-caching wrapper around `infrastructure.model_loader`.

    Behavior is unchanged; see `train_or_load_models` docstring above.
    """
    return infra_train_eval_recommender(
        _users, _products, _interactions, _colmap, embedding_method,
        test_size=test_size, min_interactions=min_interactions, random_state=random_state,
    )


EVAL_COLUMNS = {
    "method": "Yöntem", "k": "K", "Coverage": "Kapsama", "Diversity": "Çeşitlilik",
    "n_users": "Kullanıcı", "n_users_zero_relevant": "Olumlu ürünü olmayan",
}

GROUP_COLUMNS = {
    "n": "Kullanıcı", "n_users": "Kullanıcı", "MAE_mean": "Ortalama hata",
    "avg_recommended_price": "Ortalama fiyat", "unique_brands_recommended": "Farklı marka",
    "unique_items_recommended": "Farklı ürün",
}


def group_table(report: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Grup raporunu Türkçe değer ve sütun adlarıyla döndürür."""
    out = report.assign(**{group_col: report[group_col].map(value_label)})
    names = {c: column_label(c.removeprefix("MAE_")) for c in out.columns if c.startswith("MAE_")}
    return out.rename(columns={**names, **GROUP_COLUMNS, group_col: column_label(group_col)})


def feature_label(feature: str) -> str:
    """'Skin_Type_Oily' -> 'Cilt tipi: Yağlı'"""
    for column in ("Skin_Type", "Skin_Tone", "Climate", "Diet"):
        if feature.startswith(f"{column}_"):
            return f"{column_label(column)}: {value_label(feature.removeprefix(f'{column}_'))}"
    return feature


def product_table(products: pd.DataFrame, recs: list[tuple[int, float]], colmap, topn: int = 10):
    pid_col = colmap.product_id
    df = pd.DataFrame(recs, columns=[pid_col, "Uygunluk Skoru"])
    out = df.merge(products, on=pid_col, how="left")
    out["İçerik"] = out["ingredients_tokens"].map(lambda tokens: ", ".join(value_label(t) for t in tokens))
    cols = [pid_col] + [c for c in ["Brand", "Price", "İçerik"] if c in out.columns] + ["Uygunluk Skoru"]
    out = out[cols].head(topn)
    out["Uygunluk Skoru"] = out["Uygunluk Skoru"].round(3)
    return out.rename(columns={pid_col: "Ürün ID", "Brand": "Marka", "Price": "Fiyat"})


# =============================================================================
# ANA UYGULAMA
# =============================================================================

def main():
    inject_css()

    st.markdown(f"""
    <div class="hero">
        <h1>Kişiselleştirilmiş Cilt Bakımı Asistanı</h1>
        <p>Cilt profiline göre ürün önerir, cilt sorunlarının şiddetini tahmin eder ve
        önerilerin ne kadar güvenilir ve adil olduğunu şeffafça gösterir.</p>
    </div>
    """, unsafe_allow_html=True)

    users, products, interactions, colmap = load_all()

    with st.expander("Bu araç nasıl çalışır? (ilk kullanımda göz atmanı öneririz)", expanded=False):
        c1, c2, c3 = st.columns(3)
        steps = [
            ("1", "Profilini seç", "Cilt tipini, tonunu, iklimini gir ya da veri setinden hazır bir kullanıcı seç."),
            ("2", "Öneri ve analiz al", "Sana uygun ürünler ve cilt sorunlarının tahmini şiddeti (akne, kuruluk, vb.) hesaplanır."),
            ("3", "Güvenilirliği incele", "Modelin ne kadar isabetli olduğunu ve farklı gruplar için adil davranıp davranmadığını gör."),
        ]
        for col, (num, title, desc) in zip([c1, c2, c3], steps):
            with col:
                st.markdown(f"""
                <div class="step-card">
                    <div class="step-num">{num}</div>
                    <div class="step-title">{title}</div>
                    <div class="step-desc">{desc}</div>
                </div>
                """, unsafe_allow_html=True)

    # -------------------------------------------------------------------
    # SIDEBAR
    # -------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### Kontroller")
        mode = st.radio(
            "Nasıl başlamak istersin?",
            ["Profilimi gir (yeni kullanıcı)", "Kayıtlı bir kullanıcı seç"],
            help="Yeni kullanıcı: cilt tipi/tonu gibi bilgileri kendin girersin. "
                 "Kayıtlı kullanıcı: veri setindeki bir kullanıcıyı seçip onun için öneri üretirsin."
        )
        k = st.slider("Kaç ürün önerilsin?", 5, 30, 10)

        embedding_method = "tfidf"
        methods = available_embedding_methods()
        if len(methods) > 1:
            with st.expander("Gelişmiş ayarlar"):
                embedding_method = st.selectbox("İçerik analiz yöntemi", methods)

    engine_ok = has_lightfm()
    is_cold_start = mode.startswith("Profilimi")

    with st.spinner("Modeller hazırlanıyor..."):
        try:
            bundle, rec_art, concern_art, concern_report = train_or_load_models(
                users, products, interactions, colmap, embedding_method
            )
        except ImportError as e:
            logger.exception("Model eğitimi sırasında import hatası")
            st.error(str(e))
            st.stop()
        except Exception as e:
            logger.exception("Model eğitimi sırasında beklenmeyen hata")
            st.error(f"Beklenmeyen bir hata oluştu: {e}")
            st.stop()

    user_feat = bundle.user_features
    item_feat = bundle.item_features
    inter_mat = bundle.interactions_mat
    user_ohe = bundle.user_ohe
    user_ohe_cols = bundle.user_ohe_cols

    tab_recs, tab_eval, tab_viz, tab_bias, tab_about, tab_routine = st.tabs(
        ["Öneri Al", "Ne Kadar Güvenilir?", "Ürünleri Keşfet", "Adalet Kontrolü", "Hakkında", "Rutinim"]
    )

    # =========================================================
    # TAB 1: Öneri Al
    # =========================================================
    with tab_recs:
        section_intro(
            "ÖNERİ MOTORU",
            "Profiline göre sana uygun ürünleri sıralar ve cilt sorunlarının tahmini şiddetini gösterir."
        )

        left, right = st.columns([1, 1.3])

        if not is_cold_start:
            with left:
                with st.container(border=True):
                    st.markdown("#### Kayıtlı kullanıcı seç")
                    uid = st.selectbox("Kullanıcı ID", users[colmap.user_id].astype(int).unique()[:2000])
                    go_btn = st.button("Öneri üret", type="primary", use_container_width=True)
                    if go_btn:
                        recs = recommend_for_existing_user(rec_art, int(uid), user_feat, item_feat, inter_mat, k=k)
                        st.session_state["recs"] = recs
                        st.session_state["selected_user"] = int(uid)
                        st.session_state["cold_info"] = None
        else:
            with left:
                with st.container(border=True):
                    st.markdown("#### Profilini gir")

                    def pick(colname, label, help_text=None):
                        if not colname:
                            return None
                        opts = sort_values(users[colname].fillna("Unknown").astype(str).unique().tolist())
                        return st.selectbox(label, opts, format_func=value_label, help=help_text)

                    profile = {}
                    if colmap.skin_type: profile[colmap.skin_type] = pick(colmap.skin_type, "Cilt tipi")
                    if colmap.skin_tone: profile[colmap.skin_tone] = pick(colmap.skin_tone, "Cilt tonu")
                    if colmap.climate: profile[colmap.climate] = pick(colmap.climate, "Yaşadığın iklim")
                    if colmap.diet: profile[colmap.diet] = pick(colmap.diet, "Beslenme tarzın")

                    go_btn = st.button("Öneri üret", type="primary", use_container_width=True)
                    if go_btn:
                        try:
                            best_uid, sim, recs = cold_start_recommend(
                                users, colmap, rec_art, profile, user_ohe, user_ohe_cols,
                                user_feat, item_feat, inter_mat, k=k
                            )
                            st.session_state["recs"] = recs
                            st.session_state["selected_user"] = int(best_uid)
                            st.session_state["cold_info"] = {"best_uid": int(best_uid), "sim": float(sim), "profile": profile}
                        except Exception as e:
                            logger.exception("Cold-start önerisi üretilirken hata")
                            st.error(f"Öneri üretilemedi: {e}")

                    st.caption(
                        "" + ("Öneriler doğrudan profilindeki bilgilerden üretilir."
                                  if engine_ok else
                                  "Öneriler, profili sana en çok benzeyen 5 kullanıcının tercihlerine dayanır.")
                    )

        with right:
            recs = st.session_state.get("recs")
            if recs:
                cold_info = st.session_state.get("cold_info")
                if cold_info:
                    st.markdown(f"""
                    <div class="info-card">
                    En benzer profil: <b>Kullanıcı #{cold_info['best_uid']}</b>
                    &nbsp;·&nbsp; benzerlik skoru: <b>{cold_info['sim']:.2f}</b>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("#### Senin için önerilen ürünler")
                table = product_table(products, recs, colmap, topn=k)
                st.dataframe(table, use_container_width=True, hide_index=True)

                with st.expander("İlk öneri neden çıktı?"):
                    ref_uid = st.session_state["selected_user"]
                    ref_items = top_rated_items_for_user(interactions, colmap, ref_uid, top_n=10)
                    if recs and ref_items:
                        exp = explain_recommendation_by_ingredient_overlap(products, colmap, recs[0][0], ref_items)
                        if exp["shared_ingredients"]:
                            brand_txt = f"**{exp['recommended_brand']}**" if exp.get("recommended_brand") else "Bu ürün"
                            st.write(
                                f"{brand_txt} (Ürün ID={recs[0][0]}), referans profilin beğendiği ürünlerle "
                                f"**{exp['shared_count']}** ortak bileşen paylaşıyor:"
                            )
                            chip_html = " ".join(
                                f'<span class="badge badge-green" style="margin:2px;">{value_label(ing)}</span>'
                                for ing in exp["shared_ingredients"]
                            )
                            st.markdown(chip_html, unsafe_allow_html=True)
                        else:
                            st.write("Belirgin bir ortak bileşen bulunamadı; öneri kolektif etkileşim örüntülerinden geliyor olabilir.")
                    else:
                        st.write("Açıklama için yeterli veri yok.")

                st.markdown("#### Cilt sorunları şiddet tahmini")
                if cold_info:
                    pred = predict_severity(concern_art, cold_info["profile"])
                    active_profile = cold_info["profile"]
                else:
                    urow = users[users[colmap.user_id].astype(int) == int(st.session_state["selected_user"])].iloc[0]
                    active_profile = {c: str(urow[c]) for c in concern_art.feature_cols}
                    pred = predict_severity(concern_art, active_profile)

                with st.container(border=True):
                    render_severity_gauges(pred, max_value=10.0)
                    st.caption("Yeşil: düşük · Turuncu: orta · Kırmızı: yüksek (0-10 ölçeğinde tahmini skor)")

                with st.expander("Bu tahmin neden bu şekilde çıktı? (SHAP)"):
                    try:
                        explanations = explain_severity_prediction(concern_art, active_profile, top_n=5)
                        for target, feats in explanations.items():
                            pretty = column_label(target)
                            st.markdown(f"**{pretty}**")
                            exp_df = pd.DataFrame([
                                {**f, "feature": feature_label(f["feature"])} for f in feats
                            ]).rename(columns={"feature": "Özellik", "shap_value": "Etki"})
                            st.dataframe(exp_df, use_container_width=True, hide_index=True)
                    except ImportError as e:
                        st.info(f"SHAP kurulu değil: {e}")
                    except Exception as e:
                        logger.exception("SHAP açıklaması üretilirken hata")
                        st.warning(f"Açıklama üretilemedi: {e}")

                with st.expander("Modelin genel doğruluğu (MAE, R²)"):
                    st.dataframe(
                        concern_report.assign(target=concern_report["target"].map(column_label)).rename(
                            columns={"target": "Cilt sorunu", "R2": "R²"}
                        ),
                        use_container_width=True, hide_index=True)
            else:
                st.markdown("""
                <div class="info-card" style="text-align:center; padding: 40px 20px;">
                    Soldan profilini gir ya da bir kullanıcı seç,<br>sonra <b>Öneri üret</b> düğmesine bas.
                </div>
                """, unsafe_allow_html=True)

    # =========================================================
    # TAB 2: Değerlendirme
    # =========================================================
    with tab_eval:
        section_intro(
            "MODEL DEĞERLENDİRMESİ",
            "Öneriler rastgele veya sadece popüler ürünleri mi öneriyor, yoksa gerçekten isabetli mi? "
            "Bu sekme modeli iki basit yönteme karşı test eder."
        )

        with st.container(border=True):
            c1, c2 = st.columns(2)
            with c1:
                eval_k = st.slider("Öneri sayısı (K)", 5, 30, 10, key="eval_k",
                                    help="Her kullanıcı için en iyi kaç öneriye bakılacak.")
            with c2:
                sample_n = st.slider("Kaç kullanıcı üzerinde test edilsin?", 50, 2000, 300, step=50)

            st.caption(
                "Değerlendirme protokolü: kullanıcı etkileşimlerinin %40'ı test için ayrılır; "
                "3.0 ve üzeri puanlar \"olumlu\" kabul edilir. Test kümesinde olumlu ürünü "
                "olmayan kullanıcılar sıralama metriklerine dahil edilmez (bu kullanıcı "
                "sayısı tabloda ayrıca gösterilir)."
            )

            run_eval = st.button("Değerlendirmeyi çalıştır", type="primary")

        if run_eval:
            with st.spinner("Model sadece eğitim verisiyle yeniden eğitiliyor ve test ediliyor... (ana öneriler etkilenmez)"):
                try:
                    eval_rec_art, train_mat, eval_user_feat, eval_item_feat, test_df = train_eval_recommender(
                        users, products, interactions, colmap, embedding_method,
                        test_size=RECOMMENDED_EVAL_TEST_SIZE, min_interactions=5, random_state=42,
                    )

                    rng = np.random.RandomState(42)
                    all_uids = users[colmap.user_id].astype(int).unique()
                    sample_ids = rng.choice(all_uids, size=min(sample_n, len(all_uids)), replace=False).tolist()

                    results = []
                    score_fn = make_score_fn(eval_rec_art, eval_user_feat, eval_item_feat, train_mat)
                    results.append(evaluate_recommender(
                        score_fn, sample_ids, eval_rec_art.user_id_map, eval_rec_art.item_id_map,
                        train_mat, test_df, colmap, item_features=eval_item_feat,
                        k=eval_k, method_name="Model",
                        rating_threshold=DEFAULT_POSITIVE_RATING_THRESHOLD,
                    ))

                    n_items = train_mat.shape[1]
                    pop_order = popularity_ranking(train_mat)
                    pop_scores = np.zeros(n_items, dtype=np.float32)
                    pop_scores[pop_order] = np.arange(n_items, 0, -1)
                    results.append(evaluate_recommender(
                        lambda _u: pop_scores, sample_ids, eval_rec_art.user_id_map, eval_rec_art.item_id_map,
                        train_mat, test_df, colmap, item_features=eval_item_feat,
                        k=eval_k, method_name="En popüler ürünler",
                        rating_threshold=DEFAULT_POSITIVE_RATING_THRESHOLD,
                    ))

                    rng2 = np.random.RandomState(43)
                    results.append(evaluate_recommender(
                        lambda _u: rng2.rand(n_items), sample_ids, eval_rec_art.user_id_map, eval_rec_art.item_id_map,
                        train_mat, test_df, colmap, item_features=eval_item_feat,
                        k=eval_k, method_name="Rastgele",
                        rating_threshold=DEFAULT_POSITIVE_RATING_THRESHOLD,
                    ))

                    report = results_to_dataframe(results)
                    st.session_state["eval_report"] = report
                    logger.info(f"Değerlendirme tamamlandı: {report.to_dict('records')}")
                except Exception as e:
                    logger.exception("Değerlendirme sırasında hata")
                    st.error(f"Değerlendirme başarısız oldu: {e}")

        report = st.session_state.get("eval_report")
        if report is not None:
            best_method = report.iloc[0]["method"]
            st.markdown(f"""
            <div class="info-card">
            En yüksek NDCG@K skoruna sahip yaklaşım: <b>{best_method}</b>
            </div>
            """, unsafe_allow_html=True)

            m1, m2, m3, m4 = st.columns(4)
            model_row = report[report["method"].str.startswith("Model")].iloc[0] if any(report["method"].str.startswith("Model")) else report.iloc[0]
            m1.metric("Precision@K", f"{model_row['Precision@K']:.3f}")
            m2.metric("Recall@K", f"{model_row['Recall@K']:.3f}")
            m3.metric("NDCG@K", f"{model_row['NDCG@K']:.3f}")
            m4.metric("MAP@K", f"{model_row['MAP@K']:.3f}")

            fig = px.bar(
                report, x="method", y=["Precision@K", "Recall@K", "NDCG@K", "MAP@K"],
                barmode="group", title="Modelin basit yöntemlerle karşılaştırması",
                color_discrete_sequence=[PALETTE["primary"], PALETTE["accent"], "#7FB3A8", "#F2C078"],
            )
            fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", legend_title_text="", xaxis_title="", yaxis_title="Skor")
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("Bu metrikler ne anlama geliyor?"):
                st.markdown("""
                - **Precision@K**: Önerilen K üründen kaçı gerçekten kullanıcının ilgisini çekmiş?
                - **Recall@K**: Kullanıcının ilgilendiği ürünlerin ne kadarını K öneri içinde yakalayabildik?
                - **NDCG@K**: İsabetli önerilerin listenin ne kadar üstünde yer aldığını da hesaba katar.
                - **MAP@K**: Tüm isabetlerin ortalama sıralama kalitesi.
                - **Kapsama**: Kataloğun ne kadarı en az bir kez önerilebiliyor.
                - **Çeşitlilik**: Bir öneri listesindeki ürünlerin birbirinden ne kadar farklı olduğu.
                - **Olumlu ürünü olmayan**: Test kümesinde "olumlu" (≥3.0) hiç ürünü olmayan
                  ve bu yüzden sıralama metriklerine dahil edilmeyen kullanıcı sayısı.
                """)
            st.dataframe(report.rename(columns=EVAL_COLUMNS), use_container_width=True, hide_index=True)
        else:
            st.info("Yukarıdaki **Değerlendirmeyi çalıştır** düğmesine basarak metrikleri hesaplayabilirsin.")

    # =========================================================
    # TAB 3: Görselleştirme
    # =========================================================
    with tab_viz:
        section_intro(
            "VERİ KEŞFİ",
            "Kullanıcı ve ürün verisinin genel görünümünü keşfet."
        )

        colA, colB = st.columns(2)
        with colA:
            with st.container(border=True):
                st.markdown("#### Cilt tonu dağılımı")
                if colmap.skin_tone:
                    fig = px.histogram(
                        x=users[colmap.skin_tone].astype(str).map(value_label),
                        category_orders={"x": [
                            value_label(v) for v in sort_values(users[colmap.skin_tone].astype(str).unique().tolist())
                        ]},
                        color_discrete_sequence=[PALETTE["primary"]],
                    )
                    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white",
                                       xaxis_title="Cilt tonu", yaxis_title="Kullanıcı sayısı")
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.write("Skin_Tone kolonu yok.")

        with colB:
            with st.container(border=True):
                st.markdown("#### Ürünler birbirine ne kadar benziyor?")
                if bundle.item_embedding_dense is None:
                    st.write("Bu içerik analiz yöntemi için 2 boyutlu görselleştirme üretilemedi.")
                else:
                    emb2d = reduce_to_2d(bundle.item_embedding_dense)
                    viz_df = pd.DataFrame({
                        "x": emb2d[:, 0],
                        "y": emb2d[:, 1],
                        "Ürün ID": products[colmap.product_id].astype(int),
                        "Marka": products["Brand"] if "Brand" in products.columns else "Bilinmiyor",
                        "Fiyat": products["Price"] if "Price" in products.columns else None,
                    })
                    fig = px.scatter(
                        viz_df, x="x", y="y", hover_data=["Ürün ID", "Marka", "Fiyat"],
                        color_discrete_sequence=[PALETTE["accent"]],
                    )
                    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white",
                                       xaxis_title="", yaxis_title="")
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption("Birbirine yakın noktalar, içerik olarak benzer ürünlerdir.")

    # =========================================================
    # TAB 4: Bias / Fairness
    # =========================================================
    with tab_bias:
        section_intro(
            "ADALET KONTROLÜ",
            "Model bazı gruplara sistematik olarak daha kötü mü davranıyor? İki farklı soruyu ayrı ayrı ölçüyoruz: "
            "(1) tahmin hatası dengeli mi, (2) önerilen ürünler (fiyat/çeşitlilik) dengeli mi?"
        )

        candidate_group_cols = [c for c in [colmap.skin_tone, "Budget_Level", colmap.diet, colmap.climate] if c and c in users.columns]
        group_col = st.selectbox("Hangi gruba göre karşılaştıralım?", candidate_group_cols, format_func=column_label)

        colX, colY = st.columns(2)
        mae_report = pd.DataFrame()
        with colX:
            with st.container(border=True):
                st.markdown("#### Tahmin hatası dengesi")
                try:
                    mae_report = bias_report_by_group(users, colmap, concern_art, group_col=group_col, min_n=100)
                    if mae_report is None or mae_report.empty:
                        st.write("Yeterli veri yok.")
                    else:
                        st.dataframe(group_table(mae_report, group_col), use_container_width=True, hide_index=True)
                except Exception as e:
                    logger.exception("MAE bias raporu üretilirken hata")
                    st.write("Bias raporu üretilemedi:", e)

        with colY:
            with st.container(border=True):
                st.markdown("#### Öneri maruziyeti dengesi")
                n_sample_users = st.slider("Örneklenen kullanıcı sayısı", 50, 1000, 200, step=50)
                if st.button("Maruziyet analizini çalıştır"):
                    with st.spinner("Örneklem için öneriler üretiliyor..."):
                        try:
                            rng = np.random.RandomState(7)
                            all_uids = users[colmap.user_id].astype(int).unique()
                            sample_uids = rng.choice(all_uids, size=min(n_sample_users, len(all_uids)), replace=False)
                            recs_by_user = {}
                            for uid in sample_uids:
                                try:
                                    recs = recommend_for_existing_user(rec_art, int(uid), user_feat, item_feat, inter_mat, k=k)
                                    recs_by_user[int(uid)] = [pid for pid, _ in recs]
                                except Exception:
                                    continue
                            exposure_report = recommendation_exposure_by_group(
                                recs_by_user, users, products, colmap, group_col=group_col, min_n_users=10
                            )
                            st.session_state["exposure_report"] = exposure_report
                        except Exception as e:
                            logger.exception("Exposure analizi sırasında hata")
                            st.error(f"Maruziyet analizi başarısız oldu: {e}")

                exposure_report = st.session_state.get("exposure_report")
                if exposure_report is not None and not exposure_report.empty:
                    st.dataframe(group_table(exposure_report, exposure_report.columns[0]), use_container_width=True, hide_index=True)
                else:
                    st.write("Yukarıdaki düğmeye basarak öneri maruziyeti analizini çalıştırabilirsin.")

        st.markdown("#### Özet")
        exposure_report_final = st.session_state.get("exposure_report", pd.DataFrame())
        summary = fairness_summary(mae_report, exposure_report_final)
        flagged = "dikkat çekici" in summary
        st.markdown(f"""
        <div class="info-card" style="border-left: 4px solid {PALETTE['warning'] if flagged else PALETTE['success']};">
        {summary}
        </div>
        """, unsafe_allow_html=True)

    # =========================================================
    # TAB 5: Hakkında
    # =========================================================
    with tab_about:
        section_intro("HAKKINDA", "Bu aracın ne yapıp ne yapmadığı hakkında kısa bilgi.")

        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.markdown("""
##### Bu araç ne yapar?
- Cilt profiline göre ürün önerir
- Cilt sorunlarının (akne, kuruluk, vb.) tahmini şiddetini gösterir
- Önerilerin **isabet oranını** ölçüp basit yöntemlerle kıyaslar
- Farklı kullanıcı gruplarında **adil** davranıp davranmadığını kontrol eder
- Tahminlerini **açıklar** — "kara kutu" değildir
                """)
        with c2:
            with st.container(border=True):
                st.markdown("""
##### Bu araç ne değildir?
- Tıbbi teşhis veya tedavi aracı değildir; ciddi cilt sorunlarında bir dermatoloğa danış
- Veri setinde kişisel kimlik bilgisi tutulmaz; yalnızca kategorik özellikler ve sayısal skorlar kullanılır
- Sonuçlar, kullanılan (sentetik) veri setinin kalitesiyle sınırlıdır
                """)

        with st.container(border=True):
            st.markdown(f"""
##### Teknik özet
Öneriler: {"LightFM hibrit model" if engine_ok else "ürün içeriklerine dayalı benzerlik (TF-IDF)"} ·
Şiddet tahmini: Random Forest · Açıklamalar: SHAP
            """)

    # =========================================================
    # TAB 6: Rutinim (Routine Builder)
    # =========================================================
    with tab_routine:
        routine_report.render(
            users, products, interactions, colmap,
            bundle, rec_art, concern_art, concern_report,
            data_dir=str(DATA_DIR),
            palette=PALETTE, severity_color_fn=severity_color,
        )


if __name__ == "__main__":
    main()
