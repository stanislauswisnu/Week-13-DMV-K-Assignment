"""
Streamlit App - Customer Segmentation (Telco Customer Churn) dengan K-Prototypes
Tugas Week 13 DMV
Stanislaus Wisnu Putra Yovianto (5003241170)

Jalankan dengan:
    streamlit run app.py
"""

import os

import numpy as np
import pandas as pd
import streamlit as st

try:
    from kmodes.kprototypes import KPrototypes

    KMODES_ERROR = None
except ImportError as e:  # pragma: no cover
    KPrototypes = None
    KMODES_ERROR = e

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Konfigurasi halaman
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Telco Customer Segmentation",
    page_icon="📡",
    layout="wide",
)

if KMODES_ERROR is not None:
    st.error(
        "Library **kmodes** belum terpasang di environment ini, sehingga K-Prototypes "
        "tidak bisa dijalankan."
    )
    st.markdown(
        "**Cara memperbaiki:**\n"
        "1. Pastikan file bernama persis `requirements.txt` (pakai huruf *s*) berada di "
        "**root repository**, sejajar dengan file app.\n"
        "2. Pastikan isinya memuat baris `kmodes`.\n"
        "3. Di Streamlit Cloud: *Manage app* → *Reboot app* (atau hapus lalu deploy ulang) "
        "agar dependensi dipasang ulang.\n"
        "4. Jika dijalankan lokal: `pip install -r requirements.txt`."
    )
    st.code(str(KMODES_ERROR))
    st.stop()

DEFAULT_FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_COLUMNS = ["customerID", "Churn"] + FEATURES


# ---------------------------------------------------------------------------
# Load & preprocessing data
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Memuat dataset...")
def load_raw(source, cache_key):
    """Membaca CSV mentah dari path atau file upload (cache_key membedakan file)."""
    return pd.read_csv(source)


def preprocess(df_raw):
    """Konversi TotalCharges lalu hapus baris yang memiliki missing value (df_clean)."""
    df = df_raw.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_missing = int(df["TotalCharges"].isna().sum())
    df = df.dropna().copy()
    return df, n_missing


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------
def build_scaled_matrix(df):
    """Standarisasi fitur numerik, fitur kategorikal dibiarkan apa adanya."""
    X = df[FEATURES].copy()
    X[NUMERIC_FEATURES] = StandardScaler().fit_transform(X[NUMERIC_FEATURES])
    cat_idx = [X.columns.get_loc(c) for c in CATEGORICAL_FEATURES]
    return X, cat_idx


@st.cache_data(show_spinner="Menghitung Elbow Method (K-Prototypes)...")
def compute_elbow(_df, data_key, k_min, k_max, n_init, gamma, seed):
    X, cat_idx = build_scaled_matrix(_df)
    rows = []
    for k in range(k_min, k_max + 1):
        kp = KPrototypes(
            n_clusters=k, init="Huang", n_init=n_init, gamma=gamma, random_state=seed
        )
        kp.fit_predict(X, categorical=cat_idx)
        rows.append({"K": k, "Cost": float(kp.cost_)})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Menjalankan K-Prototypes...")
def run_clustering(_df, data_key, k, n_init, gamma, seed, sil_sample):
    X, cat_idx = build_scaled_matrix(_df)
    kp = KPrototypes(
        n_clusters=k, init="Huang", n_init=n_init, gamma=gamma, random_state=seed
    )
    clusters = kp.fit_predict(X, categorical=cat_idx)

    # Evaluasi: one-hot encoding + standarisasi untuk silhouette dan PCA
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    X_eval = preprocessor.fit_transform(_df[FEATURES])

    sample_size = min(sil_sample, X_eval.shape[0] - 1)
    score = float(
        silhouette_score(X_eval, clusters, sample_size=sample_size, random_state=seed)
    )

    pca = PCA(n_components=2, random_state=seed)
    X_dense = X_eval.toarray() if hasattr(X_eval, "toarray") else X_eval
    X_pca = pca.fit_transform(X_dense)
    df_pca = pd.DataFrame(
        {"PC1": X_pca[:, 0], "PC2": X_pca[:, 1], "Cluster": clusters.astype(str)}
    )
    return clusters, float(kp.cost_), score, df_pca, pca.explained_variance_ratio_


# ---------------------------------------------------------------------------
# Sidebar - sumber data & parameter
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Pengaturan")

st.sidebar.subheader("Sumber Data")
source_mode = st.sidebar.radio(
    "Pilih sumber data", ["Folder lokal", "Unggah file"], horizontal=True
)

df_raw = None
data_key = ""

if source_mode == "Folder lokal":
    data_dir = st.sidebar.text_input(
        "Path folder dataset",
        value="data",
        help=f"Folder yang berisi {DEFAULT_FILE}",
    )
    path = os.path.join(data_dir, DEFAULT_FILE)
    if os.path.isfile(path):
        data_key = f"{path}:{os.path.getmtime(path)}"
        df_raw = load_raw(path, data_key)
    else:
        st.sidebar.warning(f"File tidak ditemukan:\n\n{path}")
else:
    uploaded = st.sidebar.file_uploader("Telco Customer Churn (.csv)", type="csv")
    if uploaded is not None:
        data_key = f"{uploaded.name}:{uploaded.size}"
        df_raw = load_raw(uploaded, data_key)

st.sidebar.subheader("Parameter K-Prototypes")
K_MIN, K_MAX = st.sidebar.slider(
    "Rentang K untuk Elbow Method", 2, 12, (2, 7)
)
N_INIT_ELBOW = st.sidebar.slider("n_init (Elbow)", 1, 10, 5)
K = st.sidebar.slider("Jumlah cluster (K)", 2, 12, 3)
N_INIT = st.sidebar.slider("n_init (clustering akhir)", 1, 20, 10)
GAMMA = st.sidebar.number_input(
    "Gamma (bobot fitur kategorikal)", min_value=0.1, max_value=10.0, value=1.0, step=0.1
)
SEED = st.sidebar.number_input("Random state", min_value=0, value=42, step=1)
SIL_SAMPLE = st.sidebar.slider("Sample size Silhouette Score", 500, 5000, 2000, step=500)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("📡 Customer Segmentation — Telco Customer Churn")
st.caption(
    "Tugas Week 13 Data Mining and Visualization • "
    "Stanislaus Wisnu Putra Yovianto (5003241170)"
)

if df_raw is None:
    st.info(
        f"Silakan siapkan dataset terlebih dahulu melalui sidebar. Letakkan `{DEFAULT_FILE}` "
        "di folder `data/` (di samping `app.py`), atau pilih **Unggah file**."
    )
    st.stop()

missing_cols = [c for c in REQUIRED_COLUMNS if c not in df_raw.columns]
if missing_cols:
    st.error("Kolom berikut tidak ditemukan pada dataset: " + ", ".join(missing_cols))
    st.stop()

df, n_missing_total = preprocess(df_raw)

tab_eda, tab_prep, tab_elbow, tab_cluster, tab_profile = st.tabs(
    [
        "📊 Dataset & EDA",
        "🧹 Preprocessing",
        "📉 Elbow Method",
        "🧩 Hasil Clustering",
        "👥 Profil Cluster & Churn",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1 - Dataset & EDA
# ---------------------------------------------------------------------------
with tab_eda:
    st.header("Ringkasan Dataset")

    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah baris", f"{df_raw.shape[0]:,}")
    c2.metric("Jumlah kolom", df_raw.shape[1])
    c3.metric("Data duplikat", int(df_raw.duplicated().sum()))

    st.subheader("Contoh Data")
    st.dataframe(df_raw.head(), width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Statistik Deskriptif")
        st.dataframe(df_raw.describe(), width="stretch")
    with col_b:
        st.subheader("Missing Value & Tipe Data")
        info_df = pd.DataFrame(
            {
                "Tipe data": df_raw.dtypes.astype(str),
                "Missing value": df_raw.isnull().sum(),
            }
        )
        st.dataframe(info_df, width="stretch")

    st.header("Exploratory Data Analysis")

    cat_cols = st.columns(2)
    with cat_cols[0]:
        st.subheader("Distribusi Gender Pelanggan")
        st.bar_chart(df_raw["gender"].value_counts())
    with cat_cols[1]:
        st.subheader("Distribusi Senior Citizen")
        st.bar_chart(df_raw["SeniorCitizen"].value_counts().sort_index())

    cat_cols2 = st.columns(2)
    with cat_cols2[0]:
        st.subheader("Distribusi Jenis Kontrak")
        st.bar_chart(df_raw["Contract"].value_counts())
    with cat_cols2[1]:
        st.subheader("Distribusi Internet Service")
        st.bar_chart(df_raw["InternetService"].value_counts())

    st.subheader("Distribusi Fitur Numerik")
    num_choice = st.selectbox("Pilih fitur numerik", NUMERIC_FEATURES)
    n_bins = st.slider("Jumlah bin", 10, 60, 30)
    values = pd.to_numeric(df_raw[num_choice], errors="coerce").dropna()
    counts, edges = np.histogram(values, bins=n_bins)
    hist_df = pd.DataFrame(
        {"Rentang": [f"{edges[i]:.1f}" for i in range(len(counts))], "Jumlah": counts}
    ).set_index("Rentang")
    st.bar_chart(hist_df)
    if num_choice == "TotalCharges" and n_missing_total:
        st.caption(
            f"TotalCharges dikonversi ke numerik; {n_missing_total} nilai kosong diabaikan pada grafik."
        )

    st.subheader("Correlation Matrix")
    eda_numeric = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
    corr_src = df_raw[eda_numeric].copy()
    corr_src["TotalCharges"] = pd.to_numeric(corr_src["TotalCharges"], errors="coerce")
    corr = corr_src.corr()
    try:
        st.dataframe(
            corr.style.background_gradient(cmap="coolwarm", vmin=-1, vmax=1).format("{:.2f}"),
            width="stretch",
        )
    except Exception:  # matplotlib tidak tersedia
        st.dataframe(corr.round(2), width="stretch")

# ---------------------------------------------------------------------------
# Tab 2 - Preprocessing
# ---------------------------------------------------------------------------
with tab_prep:
    st.header("Preprocessing")
    st.markdown(
        "Langkah yang dilakukan, mengikuti notebook:\n"
        "1. `TotalCharges` dikonversi menjadi numerik (nilai tidak valid menjadi `NaN`).\n"
        "2. Baris yang memiliki missing value dihapus (`df_clean`).\n"
        "3. Kolom `customerID` tidak dipakai sebagai fitur (hanya sebagai identitas pelanggan).\n"
        "4. Fitur numerik distandarisasi dengan `StandardScaler`; fitur kategorikal tetap "
        "(ditangani langsung oleh K-Prototypes)."
    )

    p1, p2, p3 = st.columns(3)
    p1.metric("Missing TotalCharges", n_missing_total)
    p2.metric("Ukuran sebelum", f"{df_raw.shape[0]:,} × {df_raw.shape[1]}")
    p3.metric("Ukuran sesudah", f"{df.shape[0]:,} × {df.shape[1]}")

    st.subheader("Pembagian Fitur")
    f1, f2 = st.columns(2)
    with f1:
        st.markdown("**Fitur numerik**")
        st.code("\n".join(NUMERIC_FEATURES))
    with f2:
        st.markdown("**Fitur kategorikal**")
        st.code("\n".join(CATEGORICAL_FEATURES))

    X_scaled, _ = build_scaled_matrix(df)
    st.subheader("Fitur setelah StandardScaler (5 baris pertama)")
    st.dataframe(X_scaled.head(), width="stretch")

# ---------------------------------------------------------------------------
# Tab 3 - Elbow Method
# ---------------------------------------------------------------------------
with tab_elbow:
    st.header("Elbow Method — K-Prototypes")
    st.markdown(
        f"Menghitung cost untuk K = {K_MIN} sampai {K_MAX} (`n_init={N_INIT_ELBOW}`, "
        f"`gamma={GAMMA}`). Proses ini bisa memakan waktu beberapa menit."
    )

    if st.button("▶️ Jalankan Elbow Method", type="primary"):
        st.session_state["elbow_requested"] = True

    if st.session_state.get("elbow_requested"):
        elbow_df = compute_elbow(
            df, data_key, K_MIN, K_MAX, N_INIT_ELBOW, GAMMA, int(SEED)
        )
        st.line_chart(elbow_df.set_index("K")["Cost"], x_label="Jumlah Cluster (K)", y_label="Cost")
        st.dataframe(elbow_df, width="stretch", hide_index=True)
        st.caption("Pilih K pada titik siku (penurunan cost mulai melandai), lalu atur di sidebar.")
    else:
        st.info("Klik tombol di atas untuk menghitung Elbow Method.")

# ---------------------------------------------------------------------------
# Tab 4 - Hasil Clustering
# ---------------------------------------------------------------------------
with tab_cluster:
    st.header(f"Hasil Clustering K-Prototypes (K = {K})")

    if st.button("▶️ Jalankan Clustering", type="primary"):
        st.session_state["cluster_requested"] = True

    if not st.session_state.get("cluster_requested"):
        st.info("Klik tombol di atas untuk menjalankan K-Prototypes dengan parameter di sidebar.")
    else:
        clusters, final_cost, sil_score, df_pca, var_ratio = run_clustering(
            df, data_key, K, N_INIT, GAMMA, int(SEED), SIL_SAMPLE
        )
        df_cluster = df.copy()
        df_cluster["Cluster"] = clusters

        m1, m2, m3 = st.columns(3)
        m1.metric("Cost akhir", f"{final_cost:,.2f}")
        m2.metric("Silhouette Score", f"{sil_score:.4f}")
        m3.metric("Total explained variance (PCA)", f"{var_ratio.sum():.2%}")

        st.subheader("Jumlah Pelanggan Setiap Cluster")
        cluster_counts = df_cluster["Cluster"].value_counts().sort_index()
        st.bar_chart(cluster_counts)
        st.dataframe(
            cluster_counts.rename("Jumlah pelanggan").to_frame(), width="stretch"
        )

        st.subheader("Visualisasi Segmentasi Pelanggan — PCA")
        st.scatter_chart(
            df_pca, x="PC1", y="PC2", color="Cluster", x_label="Principal Component 1",
            y_label="Principal Component 2",
        )
        st.caption(
            f"Explained variance: PC1 = {var_ratio[0]:.2%}, PC2 = {var_ratio[1]:.2%}. "
            "Silhouette Score dihitung pada data hasil one-hot encoding dengan sampling."
        )

        with st.expander("Contoh data dengan label cluster"):
            st.dataframe(df_cluster.head(20), width="stretch")

        st.download_button(
            "⬇️ Unduh data dengan label cluster (CSV)",
            df_cluster.to_csv(index=False).encode("utf-8"),
            file_name="telco_customer_clusters.csv",
            mime="text/csv",
        )

# ---------------------------------------------------------------------------
# Tab 5 - Profil Cluster & Churn
# ---------------------------------------------------------------------------
with tab_profile:
    st.header("Profil Cluster dan Analisis Churn")

    if not st.session_state.get("cluster_requested"):
        st.info("Jalankan clustering terlebih dahulu pada tab **Hasil Clustering**.")
    else:
        cluster_numeric = df_cluster.groupby("Cluster")[NUMERIC_FEATURES].mean()
        cluster_categorical = df_cluster.groupby("Cluster")[CATEGORICAL_FEATURES].agg(
            lambda x: x.mode().iloc[0]
        )
        cluster_profile = pd.concat([cluster_numeric, cluster_categorical], axis=1)

        st.subheader("Profil Numerik (rata-rata)")
        st.dataframe(cluster_numeric.round(2), width="stretch")

        st.subheader("Profil Kategorikal (modus)")
        st.dataframe(cluster_categorical.astype(str), width="stretch")

        with st.expander("Profil lengkap (numerik + kategorikal)"):
            st.dataframe(cluster_profile.astype(str), width="stretch")

        st.subheader("Distribusi Churn pada Setiap Cluster")
        churn_counts = (
            df_cluster.groupby(["Cluster", "Churn"]).size().unstack(fill_value=0)
        )
        st.bar_chart(churn_counts)

        churn_prop = df_cluster.groupby("Cluster")["Churn"].value_counts(
            normalize=True
        ).unstack(fill_value=0)
        st.dataframe(churn_prop.style.format("{:.2%}"), width="stretch")

        st.subheader("Churn Rate Setiap Cluster (%)")
        churn_rate = df_cluster.groupby("Cluster")["Churn"].apply(
            lambda x: (x == "Yes").mean() * 100
        )
        st.bar_chart(churn_rate.rename("Churn Rate (%)"))

        highest = churn_rate.idxmax()
        lowest = churn_rate.idxmin()
        st.success(
            f"Cluster dengan churn rate tertinggi: **Cluster {highest}** "
            f"({churn_rate[highest]:.2f}%). Terendah: **Cluster {lowest}** "
            f"({churn_rate[lowest]:.2f}%)."
        )

        with st.expander("Catatan interpretasi"):
            st.markdown(
                "- K-Prototypes menggabungkan jarak numerik (Euclidean) dan kategorikal "
                "(mismatch); parameter `gamma` mengatur bobot fitur kategorikal.\n"
                "- Label `Churn` **tidak** dipakai saat clustering, hanya untuk menganalisis "
                "tiap segmen setelahnya.\n"
                "- Profil kategorikal memakai modus, sehingga hanya menggambarkan nilai "
                "paling umum dalam cluster.\n"
                "- PCA 2 dimensi hanya menangkap sebagian varians, jadi tumpang tindih "
                "antar cluster pada grafik adalah hal yang wajar."
            )
