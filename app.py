"""
Dashboard Segmentasi Pelanggan Telco - Streamlit
Tugas Week 13 Data Mining and Visualization
Stanislaus Wisnu Putra Yovianto (5003241170)

Aplikasi ini membaca HASIL analisis notebook (K-Prototypes, K = 3) dari folder data/,
jadi tidak perlu upload CSV dan tidak membutuhkan library kmodes saat dijalankan.
Data hasil dibuat oleh build_data.py.

Jalankan dengan:
    streamlit run app.py
"""

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go

    HAS_PLOTLY = True
except ImportError:  # app tetap jalan; hanya peta 3D yang menampilkan petunjuk
    go = None
    HAS_PLOTLY = False

# ---------------------------------------------------------------------------
# Konfigurasi halaman
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Segmentasi Pelanggan Telco",
    page_icon="📡",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Tema pastel biru (CSS). Dilewati bila pengguna memakai mode gelap agar teks tetap terbaca.
# Untuk slider/radio/progress berwarna biru juga, gunakan .streamlit/config.toml (opsional).
# ---------------------------------------------------------------------------
HERO_CSS = """
.hero {background: linear-gradient(135deg,#CFE4F8 0%,#E3EFFB 55%,#F1F7FD 100%);
       border: 1px solid #BCD6F0; border-radius: 18px; padding: 20px 28px; margin: 0 0 10px 0;}
.hero-title {font-size: 2rem; font-weight: 700; color: #1F3A5F; line-height: 1.25;}
.hero-sub {color: #4A6C8F; margin-top: 4px; font-size: 0.98rem;}
"""
PASTEL_CSS = """
.stApp {background: linear-gradient(180deg,#EAF3FB 0%,#F4F9FE 38%,#FFFFFF 100%);}
[data-testid="stSidebar"] {background: #DCEBFA; border-right: 1px solid #C4DBF2;}
h2, h3, h4 {color: #1F3A5F;}
[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #D3E4F6; border-radius: 14px;
    padding: 10px 14px; box-shadow: 0 1px 5px rgba(74,144,217,0.10);}
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] [data-testid="stMetric"]) {
    border-color: #C9DDF2 !important; background: rgba(255,255,255,0.55); border-radius: 16px;}
[data-testid="stMetricValue"] {font-size: 1.7rem;}
[data-testid="stMetricLabel"] *, [data-testid="stMetricValue"] * {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important;}
[data-testid="stAlert"] {border-radius: 14px;}
[data-testid="stExpander"] {background: rgba(255,255,255,0.6); border-radius: 12px;}
button[data-baseweb="tab"][aria-selected="true"] {color: #2F6DB5;}
[data-baseweb="tab-highlight"] {background-color: #4A90D9 !important;}
button[kind="primary"], button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"] {background-color: #4A90D9; border-color: #4A90D9; color: #FFFFFF;}
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="stBaseButton-primaryFormSubmit"]:hover {background-color: #3A7BC4; border-color: #3A7BC4;}
"""
st.markdown(f"<style>{HERO_CSS}</style>", unsafe_allow_html=True)
try:
    _is_dark = st.context.theme.type == "dark"
except Exception:
    _is_dark = False
if not _is_dark:
    st.markdown(f"<style>{PASTEL_CSS}</style>", unsafe_allow_html=True)

APP_DIR = Path(__file__).resolve().parent
DATA_FILES = ("customers_segmented.csv", "model_info.json")


def find_data_dir():
    """Cari folder yang berisi kedua file data: data/ di samping app, folder yang sama
    dengan app, atau folder kerja saat ini. Mengembalikan (folder, daftar lokasi dicek)."""
    candidates = []
    for base in (APP_DIR, Path.cwd(), APP_DIR.parent):
        for sub in ("data", "Data", ""):
            path = (base / sub) if sub else base
            if path not in candidates:
                candidates.append(path)
    for path in candidates:
        if all((path / f).exists() for f in DATA_FILES):
            return path, candidates
    return None, candidates


DATA_DIR, _SEARCHED = find_data_dir()

# Informasi dari notebook (output sel "Ukuran Dataset")
N_RAW = 7043
N_CLEAN = 7032

# ---------------------------------------------------------------------------
# Konstanta tampilan
# ---------------------------------------------------------------------------
SEG_META = {
    0: {
        "name": "Berisiko Tinggi",
        "color": "#EE8866",
        "badge": "orange",
        "desc": (
            "Pelanggan dengan tenure pendek (rata-rata ±17 bulan), hampir semuanya kontrak "
            "Month-to-month, memakai Fiber optic/DSL tanpa layanan keamanan dan tech support, "
            "dan separuhnya membayar dengan Electronic check."
        ),
        "strategy": [
            "Tawarkan insentif migrasi dari kontrak bulanan ke kontrak 1–2 tahun.",
            "Beri uji coba gratis Online Security / Tech Support untuk meningkatkan keterikatan.",
            "Dorong pembayaran otomatis (autopay) dan program onboarding 90 hari pertama.",
        ],
    },
    1: {
        "name": "Loyal Bernilai Tinggi",
        "color": "#4A90D9",
        "badge": "blue",
        "desc": (
            "Pelanggan paling lama (rata-rata ±58 bulan) dengan tagihan tertinggi, banyak yang "
            "berkontrak 1–2 tahun, memakai layanan tambahan dan pembayaran otomatis."
        ),
        "strategy": [
            "Pertahankan lewat program loyalitas dan layanan prioritas.",
            "Tawarkan layanan premium (bundling streaming, multiple lines) sebagai upsell.",
            "Manfaatkan sebagai sumber referral dan uji coba produk baru.",
        ],
    },
    2: {
        "name": "Hemat & Stabil",
        "color": "#59B8A0",
        "badge": "green",
        "desc": (
            "Pelanggan dengan tagihan paling rendah (±$21/bulan), hampir semuanya hanya "
            "berlangganan telepon tanpa Internet, dan churn rate paling rendah."
        ),
        "strategy": [
            "Jaga kepuasan dengan komunikasi biaya yang jelas dan stabil.",
            "Cross-sell paket Internet entry-level bagi yang berpotensi naik kelas.",
            "Prioritas retensi rendah; fokus anggaran ke segmen lain.",
        ],
    },
}
SEG_LABEL = {c: f"{c} · {m['name']}" for c, m in SEG_META.items()}
SEG_DOMAIN = [SEG_LABEL[c] for c in sorted(SEG_META)]
SEG_RANGE = [SEG_META[c]["color"] for c in sorted(SEG_META)]
SEG_SCALE = alt.Scale(domain=SEG_DOMAIN, range=SEG_RANGE)

ACCENT = "#5B9BD5"
MUTED = "#B8CCE0"
WARN = "#EE8866"

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
ADDONS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]

FEATURE_LABEL = {
    "tenure": "Lama berlangganan (tenure)",
    "MonthlyCharges": "Tagihan bulanan",
    "TotalCharges": "Total tagihan",
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    "Partner": "Punya pasangan",
    "Dependents": "Punya tanggungan",
    "PhoneService": "Layanan telepon",
    "MultipleLines": "Multiple lines",
    "InternetService": "Layanan internet",
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
    "Contract": "Jenis kontrak",
    "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Metode pembayaran",
}
SENIOR_LABEL = {0: "Bukan senior", 1: "Senior"}
SENIOR_TO_RAW = {"Bukan senior": "0", "Senior": "1"}

# Pengelompokan (bin) agar fitur numerik bisa dianalisis seperti kategori
NUM_BINS = {
    "tenure": ([0, 6, 12, 24, 48, 72], ["1–6", "7–12", "13–24", "25–48", "49–72"]),
    "MonthlyCharges": (
        [0, 35, 55, 75, 95, 120],
        ["≤ 35", "35–55", "55–75", "75–95", "> 95"],
    ),
    "TotalCharges": (
        [0, 500, 1500, 3000, 5000, 9000],
        ["≤ 500", "500–1,500", "1,500–3,000", "3,000–5,000", "> 5,000"],
    ),
}


# ---------------------------------------------------------------------------
# Memuat data hasil notebook
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Memuat data hasil analisis...")
def load_data():
    df = pd.read_csv(DATA_DIR / "customers_segmented.csv")
    info = json.loads((DATA_DIR / "model_info.json").read_text(encoding="utf-8"))

    df["SeniorCitizen"] = df["SeniorCitizen"].map(SENIOR_LABEL)
    df["Segmen"] = df["Cluster"].map(SEG_LABEL)
    df["Churned"] = (df["Churn"] == "Yes").astype(int)
    df["Status"] = np.where(df["Churned"] == 1, "Churn", "Aktif")
    for col, (bins, labels) in NUM_BINS.items():
        df[f"{col}_bin"] = pd.cut(
            df[col], bins=bins, labels=labels, include_lowest=True, ordered=True
        )
    return df, info


if DATA_DIR is None:
    st.error(
        "File data hasil analisis tidak ditemukan. Aplikasi membutuhkan **dua file**: "
        "`customers_segmented.csv` dan `model_info.json`."
    )
    st.markdown(
        "**Cara memperbaiki:** unggah kedua file itu ke repository, ke dalam folder `data/` "
        "(sejajar dengan file app) atau langsung di folder yang sama dengan file app, "
        "lalu *Reboot app*."
    )
    with st.expander("Lokasi yang sudah dicari"):
        st.code("\n".join(str(c) for c in _SEARCHED))
    st.stop()

df, info = load_data()
OVERALL_CHURN = df["Churned"].mean()
N = len(df)


# ---------------------------------------------------------------------------
# Fungsi bantu
# ---------------------------------------------------------------------------
def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def money(x, d=2):
    return f"${x:,.{d}f}"


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    ct = pd.crosstab(x, y)
    if min(ct.shape) < 2:
        return 0.0
    obs = ct.to_numpy(dtype=float)
    n = obs.sum()
    exp = np.outer(obs.sum(axis=1), obs.sum(axis=0)) / n
    chi2 = ((obs - exp) ** 2 / exp).sum()
    return float(np.sqrt(chi2 / (n * (min(obs.shape) - 1))))


def factor_column(col: str) -> str:
    """Nama kolom yang dipakai untuk analisis kategori (fitur numerik memakai bin)."""
    return f"{col}_bin" if col in NUM_BINS else col


@st.cache_data
def driver_table(seg):
    d = df if seg is None else df[df["Cluster"] == seg]
    rows = []
    for col in NUMERIC + CATEGORICAL:
        fc = factor_column(col)
        g = d.groupby(fc, observed=True)["Churned"].agg(["mean", "size"])
        g = g[g["size"] >= 30] if len(g) > 1 else g
        top = g["mean"].idxmax()
        rows.append(
            {
                "Fitur": col,
                "Faktor": FEATURE_LABEL[col],
                "V": cramers_v(d[fc].astype(str), d["Churned"]),
                "Kategori churn tertinggi": str(top),
                "Churn tertinggi": float(g.loc[top, "mean"]),
            }
        )
    return pd.DataFrame(rows).sort_values("V", ascending=False).reset_index(drop=True)


def churn_by(d: pd.DataFrame, col: str) -> pd.DataFrame:
    fc = factor_column(col)
    g = (
        d.groupby(fc, observed=True)["Churned"]
        .agg(Pelanggan="size", ChurnRate="mean")
        .reset_index()
        .rename(columns={fc: "Kategori"})
    )
    g["Kategori"] = g["Kategori"].astype(str)
    if col not in NUM_BINS:
        g = g.sort_values("ChurnRate", ascending=False).reset_index(drop=True)
    return g


def mode_share(s: pd.Series) -> str:
    vc = s.value_counts()
    return f"{vc.index[0]} ({vc.iloc[0] / len(s):.0%})"


def suggest_action(r) -> str:
    acts = []
    if r["Contract"] == "Month-to-month":
        acts.append("tawarkan kontrak 1–2 tahun")
    if r["InternetService"] != "No" and r["TechSupport"] == "No":
        acts.append("tawarkan tech support")
    if r["PaymentMethod"] == "Electronic check":
        acts.append("dorong autopay")
    if r["InternetService"] == "Fiber optic" and r["MonthlyCharges"] >= 80:
        acts.append("tinjau paket/harga")
    text = "; ".join(acts[:2]) if acts else "hubungi proaktif"
    return text[0].upper() + text[1:]


def assign_segment(values: dict):
    """Menentukan segmen terdekat dengan jarak K-Prototypes (sama seperti kmodes):
    jarak Euclidean kuadrat (fitur numerik terstandarisasi) + gamma x jumlah
    ketidakcocokan kategori."""
    mu = np.array(info["scaler_mean"])
    sd = np.array(info["scaler_scale"])
    z = (np.array([float(values[c]) for c in NUMERIC]) - mu) / sd
    gamma = info["gamma"]
    rows = []
    for k, cen in enumerate(info["centroids"]):
        d_num = float(((z - np.array(cen["numeric_scaled"])) ** 2).sum())
        mismatches = []
        for f, proto in zip(CATEGORICAL, cen["categorical"]):
            v = values[f]
            v = SENIOR_TO_RAW.get(v, v) if f == "SeniorCitizen" else v
            if str(v) != proto:
                mismatches.append(f)
        rows.append(
            {
                "Cluster": k,
                "Segmen": SEG_LABEL[k],
                "Jarak numerik": d_num,
                "Fitur kategori berbeda": len(mismatches),
                "Jarak total": d_num + gamma * len(mismatches),
            }
        )
    out = pd.DataFrame(rows)
    return int(out.loc[out["Jarak total"].idxmin(), "Cluster"]), out


def churn_bar(tbl: pd.DataFrame, overall: float, horizontal=False, height=300):
    order = list(tbl["Kategori"])
    if horizontal:
        enc_x = alt.X("ChurnRate:Q", axis=alt.Axis(format="%"), title="Churn rate")
        enc_y = alt.Y("Kategori:N", sort=order, title=None)
    else:
        enc_x = alt.X("Kategori:N", sort=order, title=None, axis=alt.Axis(labelAngle=0))
        enc_y = alt.Y("ChurnRate:Q", axis=alt.Axis(format="%"), title="Churn rate")
    bars = (
        alt.Chart(tbl)
        .mark_bar(color=ACCENT)
        .encode(
            x=enc_x,
            y=enc_y,
            tooltip=[
                alt.Tooltip("Kategori:N"),
                alt.Tooltip("ChurnRate:Q", title="Churn rate", format=".1%"),
                alt.Tooltip("Pelanggan:Q", format=","),
            ],
        )
    )
    labels = bars.mark_text(
        align="left" if horizontal else "center",
        baseline="middle" if horizontal else "bottom",
        dx=4 if horizontal else 0,
        dy=0 if horizontal else -3,
    ).encode(text=alt.Text("ChurnRate:Q", format=".1%"))
    ref_df = pd.DataFrame({"v": [overall]})
    ref = (
        alt.Chart(ref_df)
        .mark_rule(strokeDash=[5, 4], color=WARN)
        .encode(x="v:Q") if horizontal else
        alt.Chart(ref_df).mark_rule(strokeDash=[5, 4], color=WARN).encode(y="v:Q")
    )
    return (bars + labels + ref).properties(height=height, width="container")


def project_pca3(values: dict) -> np.ndarray:
    """Menempatkan satu pelanggan pada ruang PCA 3D yang sama dengan peta segmen
    (standarisasi numerik + one-hot kategorikal -> dikurangi mean -> dikalikan komponen PCA)."""
    mu = np.array(info["scaler_mean"])
    sd = np.array(info["scaler_scale"])
    vec = list((np.array([float(values[c]) for c in NUMERIC]) - mu) / sd)
    for f in CATEGORICAL:
        v = values[f]
        v = SENIOR_TO_RAW.get(v, v) if f == "SeniorCitizen" else v
        vec += [1.0 if str(v) == lvl else 0.0 for lvl in info["onehot_levels"][f]]
    comp = np.array(info["pca3"]["components"])
    return comp @ (np.array(vec) - np.array(info["pca3"]["mean"]))


def confidence_label(dist_tbl: pd.DataFrame):
    """Seberapa jelas pelanggan masuk ke satu segmen: rasio jarak terdekat vs terdekat kedua."""
    d = dist_tbl.sort_values("Jarak total").reset_index(drop=True)
    d1, d2 = float(d.loc[0, "Jarak total"]), float(d.loc[1, "Jarak total"])
    ratio = d1 / d2 if d2 > 0 else 1.0
    if ratio <= 0.5:
        level = "Tinggi"
    elif ratio <= 0.8:
        level = "Sedang"
    else:
        level = "Rendah"
    return level, ratio, d.loc[1, "Segmen"]


def hover_text(d: pd.DataFrame) -> list:
    return (
        "Segmen " + d["Segmen"]
        + "<br>Tenure: " + d["tenure"].astype(str) + " bln"
        + "<br>Tagihan: $" + d["MonthlyCharges"].round(2).astype(str)
        + "<br>Kontrak: " + d["Contract"]
        + "<br>Status: " + d["Status"]
    ).tolist()


def fig_3d(pts, bg=None, query=None, centroids=True, height=620):
    """Scatter 3D interaktif (PC1-PC3) berwarna per segmen. `bg` = titik latar yang diredupkan,
    `query` = (x, y, z, label) untuk menandai pelanggan yang dicari."""
    ev3 = info["pca3_explained_variance"]
    fig = go.Figure()
    if bg is not None and len(bg):
        fig.add_trace(go.Scatter3d(
            x=bg["PC1"], y=bg["PC2"], z=bg["PC3"], mode="markers", name="Pelanggan lain",
            marker=dict(size=2, color="#9DB4CC", opacity=0.18), hoverinfo="skip",
        ))
    for c in sorted(SEG_META):
        d = pts[pts["Cluster"] == c]
        if d.empty:
            continue
        fig.add_trace(go.Scatter3d(
            x=d["PC1"], y=d["PC2"], z=d["PC3"], mode="markers", name=SEG_LABEL[c],
            marker=dict(size=3.5, color=SEG_META[c]["color"], opacity=0.65),
            hovertext=hover_text(d), hoverinfo="text",
        ))
    if centroids:
        cen = df.groupby("Cluster")[["PC1", "PC2", "PC3"]].mean()
        fig.add_trace(go.Scatter3d(
            x=cen["PC1"], y=cen["PC2"], z=cen["PC3"], mode="markers+text", name="Pusat segmen",
            text=[f"Pusat {c}" for c in cen.index], textposition="top center",
            textfont=dict(size=12, color="#1F3A5F"),
            marker=dict(size=7, symbol="diamond", color=[SEG_META[c]["color"] for c in cen.index],
                        line=dict(color="#1F3A5F", width=3)),
            hovertemplate="Pusat segmen %{text}<extra></extra>",
        ))
    if query is not None:
        qx, qy, qz, qlabel = query
        fig.add_trace(go.Scatter3d(
            x=[qx], y=[qy], z=[qz], mode="markers+text", name="Pelanggan yang dicari",
            text=["  " + qlabel], textposition="middle right", textfont=dict(size=13, color="#1F3A5F"),
            marker=dict(size=11, symbol="diamond", color="#1F3A5F", line=dict(color="#FFFFFF", width=3)),
            hovertemplate="Pelanggan yang dicari<br>PC1 %{x:.2f} · PC2 %{y:.2f} · PC3 %{z:.2f}<extra></extra>",
        ))
    axis = dict(backgroundcolor="#F4F9FE", gridcolor="#D5E4F3", zerolinecolor="#B8CCE0", showbackground=True)
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=-0.08, x=0),
        scene=dict(
            xaxis=dict(title=f"PC1 ({ev3[0]:.0%})", **axis),
            yaxis=dict(title=f"PC2 ({ev3[1]:.0%})", **axis),
            zaxis=dict(title=f"PC3 ({ev3[2]:.0%})", **axis),
            aspectmode="data",
            camera=dict(eye=dict(x=0.9, y=-1.55, z=0.85), center=dict(x=0, y=0, z=-0.05)),
        ),
    )
    return fig


def show_plotly(fig, key=None):
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:  # Streamlit versi lama
        st.plotly_chart(fig, use_container_width=True, key=key)


PLOTLY_HINT = (
    "Library **plotly** belum terpasang, sehingga peta 3D tidak bisa ditampilkan. "
    "Tambahkan baris `plotly` ke `requirements.txt`, lalu *Reboot app*."
)
HAS_3D = HAS_PLOTLY and "PC3" in df.columns and "pca3" in info and "onehot_levels" in info
THREED_HINT = PLOTLY_HINT if not HAS_PLOTLY else (
    "Data untuk peta 3D belum ada di folder data. Ganti `customers_segmented.csv` dan "
    "`model_info.json` dengan versi terbaru (yang memuat kolom PC3), lalu *Reboot app*."
)
EV3_TXT = (
    f" (3 dimensi: {pct(sum(info['pca3_explained_variance']))})"
    if "pca3_explained_variance" in info else ""
)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("📡 Tentang Dashboard")
    st.write(
        "Segmentasi pelanggan Telco memakai **K-Prototypes** (data campuran numerik dan "
        "kategorikal). Variabel **Churn tidak dipakai** membentuk cluster; ia dianalisis "
        "setelah segmen terbentuk."
    )
    st.divider()
    st.caption("**Model**")
    st.caption(
        f"K = {info['k']} · gamma = {info['gamma']} · init = Huang · "
        f"random_state = {info['seed']}"
    )
    st.caption("**Data**")
    st.caption(
        f"Telco Customer Churn · {N_RAW:,} baris asli → {N_CLEAN:,} baris setelah "
        "cleaning (11 baris `TotalCharges` kosong dihapus)."
    )
    st.divider()
    st.caption("Tugas Week 13 · Data Mining and Visualization")
    st.caption("Stanislaus Wisnu Putra Yovianto (5003241170)")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="hero"><div class="hero-title">📡 Dashboard Segmentasi Pelanggan Telco</div>'
    '<div class="hero-sub">Hasil segmentasi pelanggan dengan K-Prototypes, penyebab churn, '
    "dan prioritas retensi.</div></div>",
    unsafe_allow_html=True,
)

tab_sum, tab_seg, tab_churn, tab_risk, tab_search, tab_method = st.tabs(
    [
        "📋 Ringkasan",
        "🧩 Segmen Pelanggan",
        "🔍 Penyebab Churn",
        "⚠️ Pelanggan Berisiko",
        "🔎 Pencarian Segmen",
        "📐 Metodologi",
    ]
)

seg_stats = (
    df.groupby("Cluster")
    .agg(
        Pelanggan=("Cluster", "size"),
        Tenure=("tenure", "mean"),
        Bulanan=("MonthlyCharges", "mean"),
        Total=("TotalCharges", "mean"),
        Churn=("Churned", "mean"),
        Pendapatan=("MonthlyCharges", "sum"),
    )
    .sort_index()
)
seg_stats["PctPelanggan"] = seg_stats["Pelanggan"] / N
seg_stats["PctPendapatan"] = seg_stats["Pendapatan"] / seg_stats["Pendapatan"].sum()

# ===========================================================================
# TAB 1 - RINGKASAN
# ===========================================================================
with tab_sum:
    st.subheader("Ringkasan Eksekutif")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total pelanggan", f"{N:,}")
    k2.metric("Churn rate keseluruhan", pct(OVERALL_CHURN))
    k3.metric("Rata-rata tenure", f"{df['tenure'].mean():.1f} bln")
    k4.metric("Rata-rata tagihan bulanan", money(df["MonthlyCharges"].mean()))
    k5.metric(
        "Silhouette score",
        f"{info['silhouette']:.3f}",
        help="Ukuran keterpisahan cluster (−1 sampai 1). Nilai ±0,25 berarti segmen "
        "terbentuk tetapi saling beririsan.",
    )

    s0, s1, s2 = seg_stats.loc[0], seg_stats.loc[1], seg_stats.loc[2]
    st.info(
        f"**Temuan utama:** Segmen **{SEG_LABEL[0]}** adalah segmen terbesar "
        f"({pct(s0['PctPelanggan'], 0)} pelanggan) dan menyumbang "
        f"{pct(s0['PctPendapatan'], 0)} pendapatan bulanan, tetapi churn rate-nya "
        f"{pct(s0['Churn'])} — {s0['Churn'] / OVERALL_CHURN:.1f}× rata-rata keseluruhan. "
        f"Segmen **{SEG_LABEL[1]}** relatif loyal (churn {pct(s1['Churn'])}) dengan "
        f"kontribusi {pct(s1['PctPendapatan'], 0)} pendapatan, sedangkan segmen "
        f"**{SEG_LABEL[2]}** paling stabil (churn {pct(s2['Churn'])}) namun bernilai kecil "
        f"({pct(s2['PctPendapatan'], 0)} pendapatan)."
    )

    st.markdown("#### Tiga segmen pelanggan")
    cols = st.columns(3)
    for c, col in zip(sorted(SEG_META), cols):
        r = seg_stats.loc[c]
        with col.container(border=True):
            st.markdown(f":{SEG_META[c]['badge']}-badge[Segmen {c}] **{SEG_META[c]['name']}**")
            m1, m2 = st.columns(2)
            m1.metric("Pelanggan", f"{int(r['Pelanggan']):,}")
            m2.metric("Churn rate", pct(r["Churn"]))
            m3, m4 = st.columns(2)
            m3.metric("Tenure (bln)", f"{r['Tenure']:.1f}")
            m4.metric("Tagihan ($)", money(r["Bulanan"]), help="Rata-rata tagihan bulanan")
            st.caption(f"**{pct(r['PctPelanggan'], 1)}** dari seluruh pelanggan · " + SEG_META[c]["desc"])

    st.markdown("#### Perbandingan antar segmen")
    chart_df = seg_stats.reset_index()
    chart_df["Segmen"] = chart_df["Cluster"].map(SEG_LABEL)

    left, right = st.columns(2)
    with left:
        st.markdown("**Jumlah pelanggan per segmen**")
        ch = (
            alt.Chart(chart_df)
            .mark_bar()
            .encode(
                x=alt.X("Segmen:N", sort=SEG_DOMAIN, title=None, axis=alt.Axis(labelAngle=0, labelLimit=220)),
                y=alt.Y("Pelanggan:Q", title="Jumlah pelanggan"),
                color=alt.Color("Segmen:N", scale=SEG_SCALE, legend=None),
                tooltip=["Segmen:N", alt.Tooltip("Pelanggan:Q", format=",")],
            )
        )
        txt = ch.mark_text(dy=-6).encode(text=alt.Text("Pelanggan:Q", format=","))
        st.altair_chart((ch + txt).properties(height=300, width="container"))
    with right:
        st.markdown("**Churn rate per segmen**")
        ch = (
            alt.Chart(chart_df)
            .mark_bar()
            .encode(
                x=alt.X("Segmen:N", sort=SEG_DOMAIN, title=None, axis=alt.Axis(labelAngle=0, labelLimit=220)),
                y=alt.Y("Churn:Q", axis=alt.Axis(format="%"), title="Churn rate"),
                color=alt.Color("Segmen:N", scale=SEG_SCALE, legend=None),
                tooltip=["Segmen:N", alt.Tooltip("Churn:Q", format=".1%", title="Churn rate")],
            )
        )
        txt = ch.mark_text(dy=-6).encode(text=alt.Text("Churn:Q", format=".1%"))
        ref = (
            alt.Chart(pd.DataFrame({"v": [OVERALL_CHURN]}))
            .mark_rule(strokeDash=[5, 4], color="#888")
            .encode(y="v:Q")
        )
        st.altair_chart((ch + txt + ref).properties(height=300, width="container"))
        st.caption(f"Garis putus-putus = rata-rata keseluruhan ({pct(OVERALL_CHURN)}).")

    st.markdown("**Porsi pelanggan vs porsi pendapatan bulanan**")
    share_df = pd.concat(
        [
            chart_df[["Segmen"]].assign(Ukuran="Porsi pelanggan", Nilai=chart_df["PctPelanggan"]),
            chart_df[["Segmen"]].assign(Ukuran="Porsi pendapatan bulanan", Nilai=chart_df["PctPendapatan"]),
        ]
    )
    ch = (
        alt.Chart(share_df)
        .mark_bar()
        .encode(
            y=alt.Y("Ukuran:N", title=None, sort=["Porsi pelanggan", "Porsi pendapatan bulanan"], axis=alt.Axis(labelLimit=220)),
            x=alt.X("Nilai:Q", stack="normalize", axis=alt.Axis(format="%"), title=None),
            color=alt.Color("Segmen:N", scale=SEG_SCALE, legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Segmen:N", "Ukuran:N", alt.Tooltip("Nilai:Q", format=".1%")],
        )
        .properties(height=190, width="container")
    )
    st.altair_chart(ch)

    with st.expander("Cara membaca dashboard ini"):
        st.markdown(
            "- **Segmen Pelanggan**: profil lengkap tiap segmen dan peta PCA.\n"
            "- **Penyebab Churn**: faktor apa yang paling berkaitan dengan pelanggan berhenti.\n"
            "- **Pelanggan Berisiko**: daftar pelanggan aktif dengan skor risiko churn tertinggi.\n"
            "- **Pencarian Segmen**: tentukan segmen untuk profil pelanggan tertentu (lengkap dengan posisinya di peta 3D) atau cari pelanggan berdasarkan kriteria.\n"
            "- **Metodologi**: Elbow Method, evaluasi, EDA, dan batasan analisis."
        )

# ===========================================================================
# TAB 2 - SEGMEN PELANGGAN
# ===========================================================================
with tab_seg:
    st.subheader("Profil Segmen Pelanggan")

    sel = st.radio(
        "Pilih segmen untuk dilihat detailnya",
        options=sorted(SEG_META),
        format_func=lambda c: SEG_LABEL[c],
        horizontal=True,
        key="seg_select",
    )
    r = seg_stats.loc[sel]
    with st.container(border=True):
        st.markdown(f":{SEG_META[sel]['badge']}-badge[Segmen {sel}] **{SEG_META[sel]['name']}**")
        st.write(SEG_META[sel]["desc"])
        a, b, c_, d_, e_ = st.columns(5)
        a.metric("Pelanggan", f"{int(r['Pelanggan']):,}")
        b.metric("Churn rate", pct(r["Churn"]))
        c_.metric("Tenure rata-rata", f"{r['Tenure']:.1f} bln")
        d_.metric("Tagihan bulanan", money(r["Bulanan"]))
        e_.metric("Total tagihan", money(r["Total"], 0))
        st.markdown("**Strategi yang disarankan**")
        for s in SEG_META[sel]["strategy"]:
            st.markdown(f"- {s}")

    st.markdown("#### Perbandingan numerik semua segmen")
    num_tbl = pd.DataFrame(
        {
            "Segmen": [SEG_LABEL[c] for c in seg_stats.index],
            "Pelanggan": seg_stats["Pelanggan"].astype(int).to_numpy(),
            "% pelanggan": (seg_stats["PctPelanggan"] * 100).to_numpy(),
            "Tenure (bln)": seg_stats["Tenure"].to_numpy(),
            "Tagihan bulanan ($)": seg_stats["Bulanan"].to_numpy(),
            "Total tagihan ($)": seg_stats["Total"].to_numpy(),
            "Churn rate (%)": (seg_stats["Churn"] * 100).to_numpy(),
            "% pendapatan": (seg_stats["PctPendapatan"] * 100).to_numpy(),
        }
    )
    st.dataframe(
        num_tbl,
        hide_index=True,
        width="stretch",
        column_config={
            "Pelanggan": st.column_config.NumberColumn(format="%d"),
            "% pelanggan": st.column_config.NumberColumn(format="%.1f%%"),
            "Tenure (bln)": st.column_config.NumberColumn(format="%.1f"),
            "Tagihan bulanan ($)": st.column_config.NumberColumn(format="$%.2f"),
            "Total tagihan ($)": st.column_config.NumberColumn(format="$%,.0f"),
            "Churn rate (%)": st.column_config.NumberColumn(format="%.1f%%"),
            "% pendapatan": st.column_config.NumberColumn(format="%.1f%%"),
        },
    )

    st.markdown("#### Komposisi layanan per segmen")
    comp_feat = st.selectbox(
        "Pilih fitur",
        options=CATEGORICAL,
        index=CATEGORICAL.index("Contract"),
        format_func=lambda c: FEATURE_LABEL[c],
        key="seg_comp_feat",
    )
    comp = (
        df.groupby(["Segmen", comp_feat], observed=True).size().reset_index(name="n")
    )
    comp["Persen"] = comp["n"] / comp.groupby("Segmen")["n"].transform("sum")
    ch = (
        alt.Chart(comp)
        .mark_bar()
        .encode(
            y=alt.Y("Segmen:N", sort=SEG_DOMAIN, title=None),
            x=alt.X("Persen:Q", stack="normalize", axis=alt.Axis(format="%"), title="Persentase pelanggan"),
            color=alt.Color(f"{comp_feat}:N", title=FEATURE_LABEL[comp_feat], scale=alt.Scale(scheme="set2")),
            tooltip=[
                "Segmen:N",
                alt.Tooltip(f"{comp_feat}:N", title=FEATURE_LABEL[comp_feat]),
                alt.Tooltip("Persen:Q", format=".1%"),
                alt.Tooltip("n:Q", title="Pelanggan", format=","),
            ],
        )
        .properties(height=190, width="container")
    )
    st.altair_chart(ch)

    st.markdown("#### Profil kategorikal (nilai paling sering, dengan persentasenya)")
    cat_profile = pd.DataFrame(
        {
            SEG_LABEL[c]: {
                FEATURE_LABEL[f]: mode_share(df.loc[df["Cluster"] == c, f]) for f in CATEGORICAL
            }
            for c in sorted(SEG_META)
        }
    )
    st.dataframe(cat_profile, width="stretch", height=(len(cat_profile) + 1) * 35 + 3)
    st.caption("Notebook menampilkan modus saja; persentase di sini menunjukkan seberapa dominan nilai itu dalam segmen.")

    st.markdown("#### Peta segmen (PCA 2 dimensi)")
    show_all = st.checkbox("Tampilkan semua titik (lebih berat)", value=False, key="pca_all")
    pts = df if show_all else df.sample(min(3000, N), random_state=0)
    sc = (
        alt.Chart(pts[["PC1", "PC2", "Segmen", "tenure", "MonthlyCharges", "Contract"]])
        .mark_circle(size=28, opacity=0.5)
        .encode(
            x=alt.X("PC1:Q", title="Principal Component 1"),
            y=alt.Y("PC2:Q", title="Principal Component 2"),
            color=alt.Color("Segmen:N", scale=SEG_SCALE, legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Segmen:N", "tenure:Q", "MonthlyCharges:Q", "Contract:N"],
        )
        .properties(height=420, width="container")
    )
    st.altair_chart(sc)
    ev = info["pca_explained_variance"]
    st.caption(
        f"PC1 menjelaskan {pct(ev[0])} dan PC2 {pct(ev[1])} varians (total {pct(sum(ev))}). "
        + ("Menampilkan 3.000 titik acak dari 7.032 pelanggan." if not show_all else "Menampilkan seluruh pelanggan.")
        + " Irisan antar segmen wajar karena 2 dimensi hanya menangkap sebagian informasi."
    )

    st.markdown("#### Peta segmen 3D interaktif (PCA 3 dimensi)")
    if not HAS_3D:
        st.info(THREED_HINT)
    else:
        o1, o2 = st.columns(2)
        all3d = o1.checkbox("Tampilkan semua titik", value=False, key="pca3d_all")
        show_cent = o2.checkbox("Tampilkan pusat segmen", value=True, key="pca3d_cent")
        pts3 = df if all3d else df.sample(min(3000, N), random_state=0)
        show_plotly(fig_3d(pts3, centroids=show_cent), key="fig3d_segmen")
        ev3 = info["pca3_explained_variance"]
        st.caption(
            f"PC1 {pct(ev3[0])}, PC2 {pct(ev3[1])}, PC3 {pct(ev3[2])} — total {pct(sum(ev3))} varians. "
            "Seret untuk memutar, scroll untuk zoom, klik nama segmen pada legenda untuk "
            "menyembunyikan/menampilkannya, dan arahkan kursor ke titik untuk melihat detail pelanggan."
        )

    st.download_button(
        "⬇️ Unduh data pelanggan beserta segmennya (CSV)",
        df.drop(columns=["Segmen", "Churned", "Status"] + [f"{c}_bin" for c in NUM_BINS])
        .assign(SeniorCitizen=lambda x: x["SeniorCitizen"].map(SENIOR_TO_RAW).astype(int))
        .to_csv(index=False)
        .encode("utf-8"),
        file_name="telco_customers_segmented.csv",
        mime="text/csv",
    )

# ===========================================================================
# TAB 3 - PENYEBAB CHURN
# ===========================================================================
with tab_churn:
    st.subheader("Faktor yang Berkaitan dengan Churn")
    st.caption(
        "Analisis ini bersifat **asosiasi**, bukan bukti sebab-akibat: ia menunjukkan karakteristik "
        "yang paling sering muncul pada pelanggan yang berhenti."
    )

    scope = st.selectbox(
        "Cakupan analisis",
        options=["Semua pelanggan"] + [SEG_LABEL[c] for c in sorted(SEG_META)],
        key="churn_scope",
    )
    seg_filter = None if scope == "Semua pelanggan" else int(scope.split(" · ")[0])
    d_scope = df if seg_filter is None else df[df["Cluster"] == seg_filter]
    scope_churn = d_scope["Churned"].mean()

    c1, c2, c3 = st.columns(3)
    c1.metric("Pelanggan dianalisis", f"{len(d_scope):,}")
    c2.metric("Pelanggan churn", f"{int(d_scope['Churned'].sum()):,}")
    c3.metric("Churn rate", pct(scope_churn))

    drivers = driver_table(seg_filter)

    st.markdown("#### Peringkat faktor berdasarkan kekuatan hubungan dengan churn")
    drv = drivers.copy()
    drv["Top"] = np.where(drv.index < 3, "3 teratas", "Lainnya")
    ch = (
        alt.Chart(drv)
        .mark_bar()
        .encode(
            y=alt.Y("Faktor:N", sort=list(drv["Faktor"]), title=None, axis=alt.Axis(labelLimit=260)),
            x=alt.X("V:Q", title="Kekuatan hubungan (Cramér's V)"),
            color=alt.Color("Top:N", scale=alt.Scale(domain=["3 teratas", "Lainnya"], range=[WARN, MUTED]), legend=None),
            tooltip=[
                "Faktor:N",
                alt.Tooltip("V:Q", format=".3f", title="Cramér's V"),
                alt.Tooltip("Kategori churn tertinggi:N"),
                alt.Tooltip("Churn tertinggi:Q", format=".1%"),
            ],
        )
        .properties(height=24 * len(drv) + 20, width="container")
    )
    st.altair_chart(ch)
    st.caption(
        "Cramér's V: 0 = tidak berhubungan, 1 = berhubungan sempurna (±0,1 lemah, ±0,3 sedang, "
        "> 0,3 kuat). Fitur numerik dikelompokkan ke beberapa rentang terlebih dulu."
    )

    top = drivers.iloc[0]
    top3 = ", ".join(f"**{x}**" for x in drivers["Faktor"].head(3))
    st.success(
        f"Tiga faktor yang paling berkaitan dengan churn pada cakupan ini: {top3}. "
        f"Pada faktor teratas ({top['Faktor']}), kategori **{top['Kategori churn tertinggi']}** "
        f"memiliki churn rate {pct(top['Churn tertinggi'])}."
    )

    st.markdown("#### Churn rate per kategori")
    feat = st.selectbox(
        "Pilih faktor",
        options=list(drivers["Fitur"]),
        format_func=lambda c: FEATURE_LABEL[c],
        key="churn_feat",
    )
    tbl = churn_by(d_scope, feat)
    left, right = st.columns([5, 4])
    with left:
        st.altair_chart(churn_bar(tbl, scope_churn))
        st.caption("Garis putus-putus = churn rate pada cakupan terpilih.")
    with right:
        st.dataframe(
            tbl.assign(**{"Churn rate (%)": tbl["ChurnRate"] * 100}).drop(columns="ChurnRate"),
            hide_index=True,
            width="stretch",
            column_config={
                "Pelanggan": st.column_config.NumberColumn(format="%d"),
                "Churn rate (%)": st.column_config.ProgressColumn(
                    format="%.1f%%", min_value=0, max_value=100
                ),
            },
        )
        small = tbl[tbl["Pelanggan"] < 50]
        if len(small):
            st.warning("Kategori dengan < 50 pelanggan: " + ", ".join(small["Kategori"]) + " — hati-hati menafsirkan.")

    st.markdown("#### Interaksi dua faktor")
    h1, h2 = st.columns(2)
    fx = h1.selectbox("Sumbu horizontal", CATEGORICAL, index=CATEGORICAL.index("Contract"), format_func=lambda c: FEATURE_LABEL[c], key="heat_x")
    fy = h2.selectbox("Sumbu vertikal", CATEGORICAL, index=CATEGORICAL.index("InternetService"), format_func=lambda c: FEATURE_LABEL[c], key="heat_y")
    if fx == fy:
        st.info("Pilih dua faktor yang berbeda.")
    else:
        heat = (
            d_scope.groupby([fx, fy], observed=True)["Churned"]
            .agg(ChurnRate="mean", n="size")
            .reset_index()
        )
        base = alt.Chart(heat).encode(
            x=alt.X(f"{fx}:N", title=FEATURE_LABEL[fx], axis=alt.Axis(labelAngle=0)),
            y=alt.Y(f"{fy}:N", title=FEATURE_LABEL[fy], axis=alt.Axis(labelLimit=220)),
        )
        rect = base.mark_rect().encode(
            color=alt.Color("ChurnRate:Q", scale=alt.Scale(domain=[0, 0.6], range=["#EAF3FB", "#EE8866"], clamp=True), legend=alt.Legend(format="%", title="Churn rate")),
            tooltip=[fx, fy, alt.Tooltip("ChurnRate:Q", format=".1%"), alt.Tooltip("n:Q", title="Pelanggan", format=",")],
        )
        text = base.mark_text(fontSize=12).encode(
            text=alt.Text("ChurnRate:Q", format=".0%"),
            color=alt.value("#1F3A5F"),
        )
        st.altair_chart((rect + text).properties(height=max(240, 60 * heat[fy].nunique()), width="container"))
        st.caption("Sel dengan pelanggan sangat sedikit bisa tampak ekstrem; arahkan kursor untuk melihat jumlahnya.")

# ===========================================================================
# TAB 4 - PELANGGAN BERISIKO
# ===========================================================================
with tab_risk:
    st.subheader("Pelanggan Aktif dengan Risiko Churn Tinggi")
    st.caption(
        "Skor risiko berasal dari model regresi logistik sederhana (**tambahan di luar notebook**) "
        "yang dihitung dengan validasi silang 5-fold, sehingga tiap pelanggan dinilai oleh model "
        "yang belum melihat labelnya. Gunakan sebagai **peringkat prioritas**, bukan kepastian."
    )

    active = df[df["Churned"] == 0].copy()

    f1, f2, f3 = st.columns([2, 2, 2])
    thr = f1.slider("Ambang skor risiko", 0.20, 0.90, 0.50, 0.05, format="%.2f", key="risk_thr")
    segs_sel = f2.multiselect("Segmen", SEG_DOMAIN, default=SEG_DOMAIN, key="risk_seg")
    contracts = sorted(df["Contract"].unique())
    contr_sel = f3.multiselect("Jenis kontrak", contracts, default=contracts, key="risk_contract")

    pool = active[active["Segmen"].isin(segs_sel) & active["Contract"].isin(contr_sel)]
    risky = pool[pool["ChurnRisk"] >= thr].sort_values("ChurnRisk", ascending=False)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pelanggan berisiko", f"{len(risky):,}", help=f"Pelanggan aktif dengan skor ≥ {thr:.2f}")
    m2.metric("% dari pelanggan aktif (terfilter)", pct(len(risky) / max(len(pool), 1)))
    m3.metric("Pendapatan bulanan berisiko", money(risky["MonthlyCharges"].sum(), 0))
    m4.metric("Rata-rata skor risiko", f"{risky['ChurnRisk'].mean():.2f}" if len(risky) else "–")

    st.markdown("#### Sebaran skor risiko pelanggan aktif")
    hist = (
        alt.Chart(pool[["ChurnRisk", "Segmen"]])
        .mark_bar()
        .encode(
            x=alt.X("ChurnRisk:Q", bin=alt.Bin(maxbins=30), axis=alt.Axis(format="%"), title="Skor risiko churn"),
            y=alt.Y("count():Q", title="Jumlah pelanggan"),
            color=alt.Color("Segmen:N", scale=SEG_SCALE, legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[alt.Tooltip("count():Q", title="Pelanggan")],
        )
    )
    rule = alt.Chart(pd.DataFrame({"v": [thr]})).mark_rule(strokeDash=[5, 4], color="#444", size=2).encode(x="v:Q")
    st.altair_chart((hist + rule).properties(height=260, width="container"))
    st.caption("Garis putus-putus = ambang risiko yang dipilih.")

    st.markdown("#### Daftar pelanggan berisiko")
    if risky.empty:
        st.info("Tidak ada pelanggan yang memenuhi filter. Turunkan ambang risiko atau ubah filter.")
    else:
        max_n = int(min(500, len(risky)))
        top_n = max_n if max_n <= 10 else st.slider("Tampilkan N pelanggan teratas", 10, max_n, min(50, max_n), key="risk_topn")
        view = risky.head(top_n).copy()
        view["Skor risiko (%)"] = view["ChurnRisk"] * 100
        view["Saran tindakan"] = view.apply(suggest_action, axis=1)
        view_show = view[
            ["customerID", "Segmen", "Skor risiko (%)", "tenure", "MonthlyCharges", "Contract",
             "InternetService", "PaymentMethod", "TechSupport", "Saran tindakan"]
        ].rename(columns={"customerID": "ID Pelanggan", "tenure": "Tenure (bln)", "MonthlyCharges": "Tagihan bulanan",
                          "Contract": "Kontrak", "InternetService": "Internet", "PaymentMethod": "Pembayaran",
                          "TechSupport": "Tech support"})
        st.dataframe(
            view_show,
            hide_index=True,
            width="stretch",
            column_config={
                "Skor risiko (%)": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
                "Tagihan bulanan": st.column_config.NumberColumn(format="$%.2f"),
            },
        )
        st.download_button(
            "⬇️ Unduh daftar pelanggan berisiko (CSV)",
            risky.assign(**{"Saran tindakan": risky.apply(suggest_action, axis=1)})[
                ["customerID", "Segmen", "ChurnRisk", "tenure", "MonthlyCharges", "Contract",
                 "InternetService", "PaymentMethod", "TechSupport", "Saran tindakan"]
            ].to_csv(index=False).encode("utf-8"),
            file_name="pelanggan_berisiko.csv",
            mime="text/csv",
        )

    with st.expander("Seberapa bisa dipercaya skor ini?"):
        avg_churned = df.loc[df["Churned"] == 1, "ChurnRisk"].mean()
        avg_active = df.loc[df["Churned"] == 0, "ChurnRisk"].mean()
        st.markdown(
            f"- AUC (validasi silang) = **{info['risk_model_auc']:.3f}** — model cukup mampu "
            "membedakan pelanggan yang churn dan yang tidak.\n"
            f"- Rata-rata skor pelanggan yang sudah churn **{avg_churned:.2f}** vs pelanggan aktif "
            f"**{avg_active:.2f}**.\n"
            "- Fitur yang dipakai sama dengan fitur clustering (tanpa `Churn` dan `customerID`).\n"
            "- Model dibuat sederhana dan hanya mengandalkan data historis; tidak menangkap "
            "kejadian di luar data (kualitas jaringan, promo pesaing, dsb.)."
        )

# ===========================================================================
# TAB 5 - PENCARIAN SEGMEN
# ===========================================================================
with tab_search:
    st.subheader("Pencarian Segmen")
    mode = st.radio(
        "Pilih mode",
        ["Tentukan segmen dari profil pelanggan", "Cari pelanggan berdasarkan kriteria"],
        horizontal=True,
        key="search_mode",
    )

    # ------------------------------------------------------------ mode 1
    if mode.startswith("Tentukan"):
        st.caption(
            "Masukkan profil pelanggan, lalu klik **Cari segmen**. Segmen ditentukan dari jarak "
            "K-Prototypes ke pusat (prototipe) tiap segmen — rumus yang sama dengan model di notebook."
        )

        def opts(col):
            return sorted(df[col].dropna().unique().tolist())

        def idx(col, value):
            o = opts(col)
            return o.index(value) if value in o else 0

        with st.form("segment_form"):
            a, b, c = st.columns(3)
            tenure = a.slider("Lama berlangganan (bulan)", 1, 72, 12)
            monthly = b.number_input("Tagihan bulanan ($)", 18.0, 120.0, 70.0, 0.05)
            auto_total = c.checkbox("Total tagihan otomatis", True)
            total_in = c.number_input("Total tagihan ($)", 0.0, 9000.0, 840.0, 10.0, disabled=False,
                                      help="Dipakai hanya jika 'Total tagihan otomatis' dimatikan. Otomatis = tenure × tagihan bulanan.")

            d1, d2, d3 = st.columns(3)
            contract = d1.selectbox("Jenis kontrak", opts("Contract"), index=idx("Contract", "Month-to-month"))
            internet = d2.selectbox("Layanan internet", opts("InternetService"), index=idx("InternetService", "Fiber optic"))
            payment = d3.selectbox("Metode pembayaran", opts("PaymentMethod"), index=idx("PaymentMethod", "Electronic check"))

            with st.expander("Parameter lanjutan"):
                e1, e2, e3, e4 = st.columns(4)
                gender = e1.selectbox("Gender", opts("gender"), index=idx("gender", "Male"))
                senior = e2.selectbox("Senior citizen", opts("SeniorCitizen"), index=idx("SeniorCitizen", "Bukan senior"))
                partner = e3.selectbox("Punya pasangan", opts("Partner"), index=idx("Partner", "No"))
                depend = e4.selectbox("Punya tanggungan", opts("Dependents"), index=idx("Dependents", "No"))
                g1, g2, g3, g4 = st.columns(4)
                phone = g1.selectbox("Layanan telepon", opts("PhoneService"), index=idx("PhoneService", "Yes"))
                mlines = g2.selectbox("Multiple lines", ["No", "Yes"], index=0)
                paperless = g3.selectbox("Paperless billing", opts("PaperlessBilling"), index=idx("PaperlessBilling", "Yes"))
                st.caption("Layanan tambahan (hanya berlaku bila berlangganan internet):")
                h = st.columns(6)
                addon_vals = {
                    a_: h[i].selectbox(FEATURE_LABEL[a_], ["No", "Yes"], index=0, key=f"addon_{a_}")
                    for i, a_ in enumerate(ADDONS)
                }
            submitted = st.form_submit_button("🔎 Cari segmen", type="primary")

        total = tenure * monthly if auto_total else total_in
        row = {
            "tenure": tenure, "MonthlyCharges": monthly, "TotalCharges": total,
            "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": depend,
            "PhoneService": phone,
            "MultipleLines": "No phone service" if phone == "No" else mlines,
            "InternetService": internet,
            "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
        }
        for a_ in ADDONS:
            row[a_] = "No internet service" if internet == "No" else addon_vals[a_]

        seg_id, dist_tbl = assign_segment(row)
        meta = SEG_META[seg_id]

        st.markdown("#### Hasil")
        with st.container(border=True):
            st.markdown(f"Pelanggan ini paling mirip dengan :{meta['badge']}-badge[Segmen {seg_id}] **{meta['name']}**")
            r1, r2, r3 = st.columns(3)
            r1.metric("Churn rate segmen", pct(seg_stats.loc[seg_id, "Churn"]))
            r2.metric("Tenure rata-rata segmen", f"{seg_stats.loc[seg_id, 'Tenure']:.1f} bln")
            r3.metric("Tagihan bulanan rata-rata segmen", money(seg_stats.loc[seg_id, "Bulanan"]))
            st.caption(meta["desc"])
            st.markdown("**Saran strategi**")
            for s in meta["strategy"]:
                st.markdown(f"- {s}")

        level, ratio, second_seg = confidence_label(dist_tbl)
        st.markdown("#### Kira-kira masuk ke mana?")
        w1, w2, w3 = st.columns(3)
        w1.metric("Segmen terdekat", SEG_LABEL[seg_id])
        w2.metric("Terdekat kedua", second_seg)
        w3.metric(
            "Tingkat keyakinan",
            level,
            help="Dihitung dari rasio jarak ke segmen terdekat dibanding terdekat kedua "
            "(≤ 0,5 tinggi; ≤ 0,8 sedang; selebihnya rendah). Ini heuristik sederhana, bukan probabilitas.",
        )
        if level == "Tinggi":
            st.success(f"Profil ini jelas masuk ke **Segmen {SEG_LABEL[seg_id]}** — jarak ke segmen ini hanya {ratio:.1%} dari jarak ke {second_seg} (segmen terdekat kedua).")
        elif level == "Sedang":
            st.info(f"Profil ini cenderung masuk ke **Segmen {SEG_LABEL[seg_id]}**, tetapi cukup mirip juga dengan {second_seg}.")
        else:
            st.warning(f"Profil ini berada di **dekat perbatasan** antara Segmen {SEG_LABEL[seg_id]} dan {second_seg}; hasilnya kurang tegas.")

        if not HAS_3D:
            st.info(THREED_HINT)
        else:
            qx, qy, qz = project_pca3(row)
            show_plotly(
                fig_3d(df.sample(min(3000, N), random_state=0), query=(qx, qy, qz, f"→ Segmen {seg_id}")),
                key="fig3d_query",
            )
            st.caption(
                "Berlian biru tua = posisi pelanggan yang dicari pada peta PCA 3D yang sama dengan peta segmen. "
                "Peta ini hanya memproyeksikan 3 dari 46 dimensi (±55% varians), sedangkan penentuan segmen "
                "memakai jarak K-Prototypes penuh — jadi titik bisa tampak dekat segmen lain meski segmen "
                "terdekatnya sudah ditentukan di atas."
            )

        sim = df[
            (df["Cluster"] == seg_id)
            & (df["Contract"] == contract)
            & (df["InternetService"] == internet)
            & ((df["tenure"] - tenure).abs() <= 6)
        ]
        st.markdown("**Pelanggan serupa dalam data**")
        if len(sim) >= 30:
            st.write(
                f"Ada **{len(sim):,}** pelanggan di segmen yang sama dengan kontrak *{contract}*, "
                f"internet *{internet}*, dan tenure {max(tenure - 6, 1)}–{tenure + 6} bulan. "
                f"Churn rate mereka **{pct(sim['Churned'].mean())}** "
                f"(rata-rata keseluruhan {pct(OVERALL_CHURN)})."
            )
        else:
            st.write(
                f"Hanya {len(sim)} pelanggan serupa pada data — terlalu sedikit untuk estimasi churn yang andal."
            )

        st.markdown("**Jarak ke tiap segmen** (makin kecil = makin mirip)")
        dplot = dist_tbl.copy()
        dplot["Terdekat"] = np.where(dplot["Cluster"] == seg_id, "Terdekat", "Lainnya")
        ch = (
            alt.Chart(dplot)
            .mark_bar()
            .encode(
                y=alt.Y("Segmen:N", sort=SEG_DOMAIN, title=None, axis=alt.Axis(labelLimit=240, labelOverlap=False)),
                x=alt.X("Jarak total:Q", title="Jarak K-Prototypes"),
                color=alt.Color("Terdekat:N", scale=alt.Scale(domain=["Terdekat", "Lainnya"], range=[ACCENT, MUTED]), legend=None),
                tooltip=["Segmen:N", alt.Tooltip("Jarak numerik:Q", format=".2f"), "Fitur kategori berbeda:Q", alt.Tooltip("Jarak total:Q", format=".2f")],
            )
            .properties(height=170, width="container")
        )
        st.altair_chart(ch)
        st.dataframe(
            dist_tbl.drop(columns="Cluster"),
            hide_index=True,
            width="stretch",
            column_config={
                "Jarak numerik": st.column_config.NumberColumn(format="%.2f"),
                "Jarak total": st.column_config.NumberColumn(format="%.2f"),
            },
        )
        st.caption(
            "Jarak total = jarak numerik (tenure, tagihan, total tagihan yang distandarkan) + gamma × "
            "jumlah fitur kategori yang berbeda dari prototipe segmen. Hasil ini hanya menunjukkan "
            "kemiripan, bukan prediksi churn."
        )

    # ------------------------------------------------------------ mode 2
    else:
        st.caption("Saring data pelanggan dengan beberapa parameter dan lihat ringkasannya.")
        f1, f2, f3 = st.columns(3)
        seg_f = f1.multiselect("Segmen", SEG_DOMAIN, default=SEG_DOMAIN, key="s_seg")
        contract_f = f2.multiselect("Jenis kontrak", sorted(df["Contract"].unique()), default=sorted(df["Contract"].unique()), key="s_contract")
        internet_f = f3.multiselect("Layanan internet", sorted(df["InternetService"].unique()), default=sorted(df["InternetService"].unique()), key="s_internet")
        g1, g2, g3 = st.columns(3)
        pay_f = g1.multiselect("Metode pembayaran", sorted(df["PaymentMethod"].unique()), default=sorted(df["PaymentMethod"].unique()), key="s_pay")
        ten_f = g2.slider("Rentang tenure (bulan)", 1, 72, (1, 72), key="s_tenure")
        mon_f = g3.slider("Rentang tagihan bulanan ($)", 18.0, 120.0, (18.0, 120.0), 1.0, key="s_monthly")
        status_f = st.radio("Status pelanggan", ["Semua", "Aktif", "Churn"], horizontal=True, key="s_status")

        res = df[
            df["Segmen"].isin(seg_f)
            & df["Contract"].isin(contract_f)
            & df["InternetService"].isin(internet_f)
            & df["PaymentMethod"].isin(pay_f)
            & df["tenure"].between(*ten_f)
            & df["MonthlyCharges"].between(*mon_f)
        ]
        if status_f != "Semua":
            res = res[res["Status"] == status_f]

        if res.empty:
            st.info("Tidak ada pelanggan yang cocok dengan kriteria tersebut.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Pelanggan ditemukan", f"{len(res):,}", help=f"{pct(len(res) / N)} dari seluruh pelanggan")
            m2.metric("Churn rate", pct(res["Churned"].mean()))
            m3.metric("Tenure rata-rata", f"{res['tenure'].mean():.1f} bln")
            m4.metric("Tagihan bulanan rata-rata", money(res["MonthlyCharges"].mean()))

            dist = res["Segmen"].value_counts().rename_axis("Segmen").reset_index(name="Pelanggan")
            ch = (
                alt.Chart(dist)
                .mark_bar()
                .encode(
                    y=alt.Y("Segmen:N", sort=SEG_DOMAIN, title=None),
                    x=alt.X("Pelanggan:Q", title="Jumlah pelanggan"),
                    color=alt.Color("Segmen:N", scale=SEG_SCALE, legend=None),
                    tooltip=["Segmen:N", alt.Tooltip("Pelanggan:Q", format=",")],
                )
                .properties(height=170, width="container")
            )
            st.altair_chart(ch)

            if HAS_3D:
                st.markdown("**Sebaran hasil pencarian di peta 3D**")
                others = df.drop(res.index)
                bg = others.sample(min(2000, len(others)), random_state=0) if len(others) else None
                show_plotly(fig_3d(res, bg=bg, centroids=False, height=520), key="fig3d_filter")
                st.caption("Titik berwarna = pelanggan yang cocok dengan kriteria; titik abu-abu pudar = pelanggan lain.")
            else:
                st.info(THREED_HINT)

            show = res[["customerID", "Segmen", "Status", "tenure", "MonthlyCharges", "TotalCharges",
                        "Contract", "InternetService", "PaymentMethod", "ChurnRisk"]].rename(
                columns={"customerID": "ID Pelanggan", "tenure": "Tenure (bln)", "MonthlyCharges": "Tagihan bulanan",
                         "TotalCharges": "Total tagihan", "Contract": "Kontrak", "InternetService": "Internet",
                         "PaymentMethod": "Pembayaran", "ChurnRisk": "Skor risiko"}
            )
            st.dataframe(
                show.head(500),
                hide_index=True,
                width="stretch",
                column_config={
                    "Tagihan bulanan": st.column_config.NumberColumn(format="$%.2f"),
                    "Total tagihan": st.column_config.NumberColumn(format="$%.2f"),
                    "Skor risiko": st.column_config.NumberColumn(format="%.2f"),
                },
            )
            if len(res) > 500:
                st.caption(f"Menampilkan 500 dari {len(res):,} baris. Unduh CSV untuk semua hasil.")
            st.download_button(
                "⬇️ Unduh hasil pencarian (CSV)",
                show.to_csv(index=False).encode("utf-8"),
                file_name="hasil_pencarian_pelanggan.csv",
                mime="text/csv",
            )

# ===========================================================================
# TAB 6 - METODOLOGI
# ===========================================================================
with tab_method:
    st.subheader("Metodologi dan Evaluasi")

    st.markdown("#### Alur analisis")
    st.markdown(
        f"1. **Cleaning** — `TotalCharges` dikonversi ke numerik; {N_RAW - N_CLEAN} baris kosong dihapus "
        f"({N_RAW:,} → {N_CLEAN:,} baris). `customerID` tidak dipakai sebagai fitur.\n"
        "2. **Fitur** — 3 numerik (`tenure`, `MonthlyCharges`, `TotalCharges`) dan 16 kategorikal. "
        "Fitur numerik distandarisasi dengan `StandardScaler`.\n"
        "3. **Clustering** — K-Prototypes (init Huang, gamma = 1, random_state = 42), K = 3 dipilih "
        "dari Elbow Method.\n"
        "4. **Evaluasi** — Silhouette score pada data one-hot (sampel 2.000) dan visualisasi PCA 2D serta 3D.\n"
        "5. **Profiling & churn** — profil numerik/kategorikal tiap segmen, lalu churn dianalisis setelah segmen terbentuk."
    )

    st.markdown("#### Elbow Method")
    elbow = pd.DataFrame(info["elbow"]).rename(columns={"k": "K", "cost": "Cost"})
    elbow["Pilihan"] = np.where(elbow["K"] == info["k"], "K terpilih", "Lainnya")
    line = alt.Chart(elbow).mark_line(color=MUTED).encode(
        x=alt.X("K:O", title="Jumlah cluster (K)", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Cost:Q", title="Cost", scale=alt.Scale(zero=False)),
    )
    pts_ = alt.Chart(elbow).mark_point(filled=True, size=110).encode(
        x="K:O", y="Cost:Q",
        color=alt.Color("Pilihan:N", scale=alt.Scale(domain=["K terpilih", "Lainnya"], range=[WARN, ACCENT]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["K:O", alt.Tooltip("Cost:Q", format=",.1f")],
    )
    st.altair_chart((line + pts_).properties(height=300, width="container"))
    drop = elbow["Cost"].diff().abs()
    st.caption(
        f"Penurunan cost terbesar terjadi dari K=2 ke K=3 ({drop.iloc[1]:,.0f}); setelah itu penurunannya "
        f"melandai (K=3→4: {drop.iloc[2]:,.0f}), sehingga K = 3 dipilih sebagai titik siku."
    )

    e1, e2, e3 = st.columns(3)
    e1.metric("Silhouette score", f"{info['silhouette']:.4f}")
    e2.metric("Varians PCA (PC1 + PC2)", pct(sum(info["pca_explained_variance"])))
    e3.metric("Cost akhir (K=3)", f"{info['final_cost']:,.1f}")

    st.markdown("#### Eksplorasi data (EDA)")
    eda_l, eda_r = st.columns(2)
    for holder, col, title in [
        (eda_l, "gender", "Distribusi gender"),
        (eda_r, "SeniorCitizen", "Distribusi senior citizen"),
        (eda_l, "Contract", "Distribusi jenis kontrak"),
        (eda_r, "InternetService", "Distribusi layanan internet"),
    ]:
        with holder:
            vc = df[col].value_counts().rename_axis("Kategori").reset_index(name="Pelanggan")
            b = (
                alt.Chart(vc)
                .mark_bar(color=ACCENT)
                .encode(
                    x=alt.X("Kategori:N", sort=list(vc["Kategori"]), title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Pelanggan:Q", title="Jumlah pelanggan"),
                    tooltip=["Kategori:N", alt.Tooltip("Pelanggan:Q", format=",")],
                )
            )
            t = b.mark_text(dy=-6).encode(text=alt.Text("Pelanggan:Q", format=","))
            st.markdown(f"**{title}**")
            st.altair_chart((b + t).properties(height=240, width="container"))

    hist_col = st.selectbox(
        "Distribusi fitur numerik",
        NUMERIC,
        format_func=lambda c: FEATURE_LABEL[c],
        key="eda_hist",
    )
    hist = (
        alt.Chart(df[[hist_col]])
        .mark_bar(color=ACCENT)
        .encode(
            x=alt.X(f"{hist_col}:Q", bin=alt.Bin(maxbins=30), title=FEATURE_LABEL[hist_col]),
            y=alt.Y("count():Q", title="Frekuensi"),
        )
        .properties(height=260, width="container")
    )
    st.altair_chart(hist)

    st.markdown("**Correlation matrix**")
    corr_src = df[["tenure", "MonthlyCharges", "TotalCharges"]].assign(
        SeniorCitizen=df["SeniorCitizen"].map(SENIOR_TO_RAW).astype(int)
    )
    corr = corr_src.corr().round(2)
    cl = (
        corr.reset_index()
        .melt(id_vars="index", var_name="Y", value_name="r")
        .rename(columns={"index": "X"})
    )
    base = alt.Chart(cl).encode(
        x=alt.X("X:N", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("Y:N", title=None)
    )
    rect = base.mark_rect().encode(
        color=alt.Color("r:Q", scale=alt.Scale(domain=[-1, 0, 1], range=["#4A90D9", "#F4F9FE", "#EE8866"]), legend=alt.Legend(title="r")),
        tooltip=["X:N", "Y:N", "r:Q"],
    )
    txt = base.mark_text().encode(
        text=alt.Text("r:Q", format=".2f"),
        color=alt.value("#1F3A5F"),
    )
    st.altair_chart((rect + txt).properties(height=300, width="container"))
    st.caption("`tenure` dan `TotalCharges` berkorelasi kuat karena total tagihan bertambah seiring lama berlangganan.")

    st.markdown("#### Batasan analisis")
    st.markdown(
        f"- Silhouette ≈ {info['silhouette']:.2f}: segmen terbentuk namun **saling beririsan**; "
        "gunakan sebagai pengelompokan praktis, bukan batas yang tegas.\n"
        f"- PCA 2 dimensi hanya menjelaskan {pct(sum(info['pca_explained_variance']))} varians{EV3_TXT}, "
        "sehingga peta PCA tidak menampilkan seluruh perbedaan antar segmen.\n"
        "- Profil kategorikal memakai nilai paling sering (modus); di dalam satu segmen tetap ada variasi.\n"
        "- Hasil clustering adalah hasil satu kali jalan dengan `random_state = 42`; K-Prototypes dapat "
        "berhenti di optimum lokal yang berbeda bila parameter atau versi library berubah.\n"
        "- Analisis penyebab churn bersifat asosiasi. Skor risiko (tab *Pelanggan Berisiko*) adalah "
        "tambahan di luar notebook."
    )
