"""
build_data.py - Membuat data hasil analisis untuk aplikasi Streamlit.

Skrip ini HANYA dijalankan sekali di komputer lokal (offline). Isinya mengulang pipeline
Notebook "Week 13 DMV Tugas v3" (K-Prototypes), lalu menyimpan hasilnya ke folder data/
agar aplikasi Streamlit tidak perlu kmodes, scikit-learn, maupun upload CSV.

Kebutuhan (hanya untuk skrip ini, TIDAK perlu di requirements.txt aplikasi):
    pip install pandas numpy scikit-learn kmodes

Cara pakai:
    python build_data.py "path/ke/WA_Fn-UseC_-Telco-Customer-Churn.csv"

Keluaran:
    data/customers_segmented.csv  -> data pelanggan + Cluster + PC1/PC2/PC3 + ChurnRisk
    data/model_info.json          -> prototipe cluster, scaler, elbow, silhouette, PCA, dsb.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from kmodes.kprototypes import KPrototypes
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
K = 3
GAMMA = 1
# Dengan kmodes 0.12.2 + numpy 2.x, n_init=5 menghasilkan angka yang identik dengan output
# notebook (cluster 3351 / 2139 / 1542, cost 40615.331). Notebook memakai n_init=10 pada
# lingkungannya; selisih hanya pada beberapa pelanggan di perbatasan cluster.
N_INIT = 5
K_RANGE = range(2, 8)

# Nilai cost Elbow Method persis seperti output notebook v3 (sel 46, K = 2..7, n_init=5).
# Dipakai langsung karena K-Prototypes bisa berhenti di optimum lokal yang sedikit berbeda
# antar versi library (khususnya K = 2, 4, 5, 6), sehingga menghitung ulang dapat
# menghasilkan angka yang tidak sama dengan laporan.
ELBOW_COSTS_NOTEBOOK = [
    55425.4803203897,
    40615.331013662326,
    37370.9819497791,
    35511.57020017788,
    33215.578752475616,
    31921.71525933403,
]

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL

# Urutan label di notebook: Cluster 0 = 3351, 1 = 2139, 2 = 1542 pelanggan.
# Label K-Prototypes bersifat acak, jadi diurutkan ulang berdasarkan ukuran cluster
# (terbesar -> 0) agar penomoran sama dengan notebook.


def main(csv_path: str) -> None:
    out_dir = Path(__file__).parent / "data"
    out_dir.mkdir(exist_ok=True)

    # ------------------------------------------------------------------ preprocessing
    df = pd.read_csv(csv_path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df_clean = df.dropna().copy().reset_index(drop=True)
    print("Ukuran setelah cleaning:", df_clean.shape)

    X = df_clean[FEATURES].copy()
    scaler = StandardScaler()
    X[NUMERIC] = scaler.fit_transform(X[NUMERIC])
    cat_idx = [X.columns.get_loc(c) for c in CATEGORICAL]

    # ------------------------------------------------------------------ elbow method
    costs = ELBOW_COSTS_NOTEBOOK

    # ------------------------------------------------------------------ clustering
    kproto = KPrototypes(n_clusters=K, init="Huang", n_init=N_INIT, gamma=GAMMA, random_state=SEED)
    raw_labels = kproto.fit_predict(X, categorical=cat_idx)

    sizes = pd.Series(raw_labels).value_counts()
    order = list(sizes.index)                      # terbesar -> terkecil
    remap = {int(old): new for new, old in enumerate(order)}
    clusters = np.array([remap[int(c)] for c in raw_labels])

    centroids = kproto.cluster_centroids_
    centroid_rows = [None] * K
    for old, new in remap.items():
        row = centroids[old]
        centroid_rows[new] = {
            "numeric_scaled": [float(v) for v in row[: len(NUMERIC)]],
            "categorical": [str(v) for v in row[len(NUMERIC):]],
        }

    df_cluster = df_clean.copy()
    df_cluster["Cluster"] = clusters

    # ------------------------------------------------------------------ evaluasi
    preprocessor = ColumnTransformer(
        [("num", StandardScaler(), NUMERIC),
         ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)]
    )
    X_eval = preprocessor.fit_transform(df_cluster[FEATURES])
    sil = float(silhouette_score(X_eval, clusters, sample_size=2000, random_state=SEED))

    X_dense = X_eval.toarray() if hasattr(X_eval, "toarray") else X_eval
    pca = PCA(n_components=2, random_state=SEED)
    pca.fit_transform(X_dense)

    # PCA 3 komponen (notebook bagian 13). PC1 dan PC2 identik dengan PCA 2 komponen di atas.
    pca3 = PCA(n_components=3, random_state=SEED)
    X_pca3 = pca3.fit_transform(X_dense)
    df_cluster["PC1"] = X_pca3[:, 0]
    df_cluster["PC2"] = X_pca3[:, 1]
    df_cluster["PC3"] = X_pca3[:, 2]
    onehot_levels = {
        f: [str(v) for v in cats]
        for f, cats in zip(CATEGORICAL, preprocessor.named_transformers_["cat"].categories_)
    }

    # ------------------------------------------------------------------ skor risiko churn
    # TAMBAHAN di luar notebook: regresi logistik sederhana. Skor tiap pelanggan adalah
    # probabilitas out-of-fold (5-fold), jadi pelanggan tidak dinilai oleh model yang
    # pernah melihat labelnya sendiri.
    y = (df_cluster["Churn"] == "Yes").astype(int).to_numpy()
    risk_model = make_pipeline(
        ColumnTransformer(
            [("num", StandardScaler(), NUMERIC),
             ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)]
        ),
        LogisticRegression(max_iter=2000),
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    risk = cross_val_predict(risk_model, df_cluster[FEATURES], y, cv=cv, method="predict_proba")[:, 1]
    auc = float(roc_auc_score(y, risk))
    df_cluster["ChurnRisk"] = risk.round(4)

    # ------------------------------------------------------------------ simpan
    df_cluster.to_csv(out_dir / "customers_segmented.csv", index=False)

    info = {
        "k": K,
        "gamma": GAMMA,
        "seed": SEED,
        "n_init": N_INIT,
        "numeric_features": NUMERIC,
        "categorical_features": CATEGORICAL,
        "scaler_mean": [float(v) for v in scaler.mean_],
        "scaler_scale": [float(v) for v in scaler.scale_],
        "centroids": centroid_rows,
        "elbow": {"k": list(K_RANGE), "cost": costs},
        "final_cost": float(kproto.cost_),
        "silhouette": sil,
        "pca_explained_variance": [float(v) for v in pca.explained_variance_ratio_],
        "pca3_explained_variance": [float(v) for v in pca3.explained_variance_ratio_],
        # Parameter proyeksi agar pelanggan baru bisa ditempatkan di peta 3D yang sama:
        # vektor = [numerik terstandar] + [one-hot tiap fitur kategorikal, urut sesuai levels]
        "pca3": {
            "mean": [float(v) for v in pca3.mean_],
            "components": [[float(v) for v in row] for row in pca3.components_],
        },
        "onehot_levels": onehot_levels,
        "risk_model_auc": auc,
    }
    (out_dir / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ ringkasan
    print("\nJumlah pelanggan per cluster:", df_cluster["Cluster"].value_counts().sort_index().to_dict())
    print("Silhouette:", sil)
    print("PCA explained variance:", pca.explained_variance_ratio_)
    print("PCA 3D explained variance:", pca3.explained_variance_ratio_, pca3.explained_variance_ratio_.sum())
    print("Churn rate (%):", (df_cluster.groupby("Cluster")["Churn"].apply(lambda s: (s == "Yes").mean() * 100)).round(3).to_dict())
    print("AUC model risiko (out-of-fold):", round(auc, 4))
    print("Tersimpan di:", out_dir)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('Gunakan: python build_data.py "path/ke/WA_Fn-UseC_-Telco-Customer-Churn.csv"')
    main(sys.argv[1])
