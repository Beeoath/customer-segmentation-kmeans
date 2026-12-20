import html
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.cluster import KMeans
import streamlit as st

st.set_page_config(
    page_title="Segmentasi Pelanggan - KMeans",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Konstanta desain: tema krem editorial dengan aksen tunggal terracotta
BG_COLOR = "#faf6ef"
SIDEBAR_BG = "#f1e9dc"
SURFACE_COLOR = "#ffffff"
BORDER_COLOR = "#eadfce"
GRID_COLOR = "#f1e9dc"
TEXT_PRIMARY = "#2b2118"
TEXT_SECONDARY = "#7a6a5a"
ACCENT = "#c2542d"
BROWN = "#5a4636"
WARM_SAND = "#b8a48d"
FONT_SERIF = "'Lora', Georgia, 'Times New Roman', serif"
FONT_SANS = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

# Maksimal 3 warna untuk seluruh grafik Plotly
PALETTE_3 = [ACCENT, BROWN, WARM_SAND]
MARKER_SYMBOLS = [
    "circle",
    "square",
    "diamond",
    "triangle-up",
    "triangle-down",
    "pentagon",
    "hexagon",
    "octagon",
    "cross",
    "bowtie",
]

# Nama default dan konfigurasi sesuai notebook Colab
DEFAULT_CSV_NAME = "Mall_Customers.csv"
FEATURE_INCOME = "Annual Income (k$)"
FEATURE_SPENDING = "Spending Score (1-100)"
REQUIRED_COLUMNS = [
    "CustomerID",
    "Gender",
    "Age",
    FEATURE_INCOME,
    FEATURE_SPENDING,
]
DEFAULT_CLUSTER_NAMES = [
    "careful customers",
    "standard customers",
    "target customers",
    "careless customers",
    "lost customers",
]


def inject_styles() -> None:
    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Lora:wght@500;600;700&display=swap');

            .stApp {{
                background-color: {BG_COLOR};
                color: {TEXT_PRIMARY};
                font-family: {FONT_SANS};
            }}
            header[data-testid="stHeader"] {{
                background-color: {BG_COLOR};
                border-bottom: 1px solid {BORDER_COLOR};
            }}
            section[data-testid="stSidebar"] {{
                background-color: {SIDEBAR_BG};
                border-right: 1px solid {BORDER_COLOR};
            }}
            .block-container {{
                padding-top: 2.25rem;
                padding-bottom: 3rem;
                max-width: 1180px;
            }}
            .app-header {{
                padding-bottom: 1.5rem;
                margin-bottom: 1.75rem;
                border-bottom: 1px solid {BORDER_COLOR};
            }}
            .app-title {{
                font-family: {FONT_SERIF};
                font-size: clamp(1.65rem, 3vw, 2.25rem);
                font-weight: 600;
                letter-spacing: -0.015em;
                color: {TEXT_PRIMARY};
                margin: 0 0 0.55rem 0;
                line-height: 1.22;
            }}
            .app-subtitle {{
                font-family: {FONT_SANS};
                font-size: 0.96rem;
                color: {TEXT_SECONDARY};
                margin: 0;
                line-height: 1.6;
                max-width: 72ch;
            }}
            .kpi-grid {{
                display: grid;
                grid-template-columns: repeat(4, minmax(0, 1fr));
                gap: 1rem;
                margin-bottom: 1.75rem;
            }}
            .kpi-card {{
                background-color: {SURFACE_COLOR};
                border: 1px solid {BORDER_COLOR};
                border-radius: 8px;
                padding: 1.15rem 1.25rem;
                display: flex;
                flex-direction: column;
                justify-content: space-between;
                min-height: 108px;
            }}
            .kpi-label {{
                font-family: {FONT_SANS};
                font-size: 0.78rem;
                font-weight: 500;
                letter-spacing: 0.02em;
                color: {TEXT_SECONDARY};
                margin-bottom: 0.55rem;
            }}
            .kpi-value {{
                font-family: {FONT_SERIF};
                font-size: 1.75rem;
                font-weight: 600;
                color: {TEXT_PRIMARY};
                font-variant-numeric: tabular-nums;
                line-height: 1.15;
            }}
            .kpi-value.accent {{
                color: {ACCENT};
            }}
            .kpi-note {{
                font-family: {FONT_SANS};
                font-size: 0.76rem;
                color: {TEXT_SECONDARY};
                margin-top: 0.45rem;
                overflow-wrap: anywhere;
            }}
            .section-label {{
                font-family: {FONT_SANS};
                font-size: 0.85rem;
                font-weight: 600;
                letter-spacing: 0.02em;
                color: {TEXT_PRIMARY};
                margin: 1rem 0 0.35rem 0;
            }}
            .section-desc {{
                font-family: {FONT_SANS};
                font-size: 0.88rem;
                color: {TEXT_SECONDARY};
                margin: 0 0 1rem 0;
                line-height: 1.55;
            }}
            .findings-box {{
                background-color: {SURFACE_COLOR};
                border: 1px solid {BORDER_COLOR};
                border-left: 3px solid {ACCENT};
                border-radius: 8px;
                padding: 1rem 1.25rem;
                margin-bottom: 1.15rem;
            }}
            .findings-title {{
                font-family: {FONT_SANS};
                font-size: 0.82rem;
                font-weight: 600;
                letter-spacing: 0.02em;
                color: {TEXT_PRIMARY};
                margin: 0 0 0.4rem 0;
            }}
            .findings-text {{
                font-family: {FONT_SANS};
                font-size: 0.9rem;
                color: {TEXT_PRIMARY};
                line-height: 1.65;
                margin: 0;
            }}
            .tab-intro {{
                font-family: {FONT_SANS};
                font-size: 0.9rem;
                color: {TEXT_SECONDARY};
                line-height: 1.6;
                margin: 0.4rem 0 1.1rem 0;
                max-width: 78ch;
            }}
            .chart-caption {{
                font-family: {FONT_SANS};
                font-size: 0.82rem;
                color: {TEXT_SECONDARY};
                line-height: 1.55;
                margin: -0.35rem 0 1.1rem 0;
            }}
            .guide-box {{
                background-color: {SURFACE_COLOR};
                border: 1px solid {BORDER_COLOR};
                border-radius: 8px;
                padding: 1rem 1.2rem;
                margin: 1rem 0 1.25rem 0;
            }}
            .guide-box h4 {{
                font-family: {FONT_SANS};
                font-size: 0.85rem;
                font-weight: 600;
                color: {TEXT_PRIMARY};
                margin: 0 0 0.5rem 0;
            }}
            .guide-box ul {{
                margin: 0;
                padding-left: 1.2rem;
            }}
            .guide-box li {{
                font-family: {FONT_SANS};
                font-size: 0.86rem;
                color: {TEXT_SECONDARY};
                line-height: 1.6;
                margin: 0 0 0.3rem 0;
            }}
            div[data-testid="stExpander"] {{
                background-color: {SURFACE_COLOR};
                border: 1px solid {BORDER_COLOR};
                border-radius: 8px;
                margin-bottom: 1.35rem;
            }}
            div[data-testid="stExpander"] summary {{
                font-family: {FONT_SANS};
                font-size: 0.88rem;
                font-weight: 500;
                color: {TEXT_PRIMARY};
            }}
            div[data-testid="stExpander"] p, div[data-testid="stExpander"] li {{
                font-family: {FONT_SANS};
                font-size: 0.86rem;
                color: {TEXT_SECONDARY};
                line-height: 1.6;
            }}
            .about-grid {{
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 1rem;
                margin-top: 0.75rem;
            }}
            .about-card {{
                background-color: {SURFACE_COLOR};
                border: 1px solid {BORDER_COLOR};
                border-radius: 8px;
                padding: 1.25rem 1.35rem;
            }}
            .about-card h4 {{
                font-family: {FONT_SERIF};
                font-size: 1rem;
                font-weight: 600;
                color: {TEXT_PRIMARY};
                margin: 0 0 0.6rem 0;
            }}
            .about-card p, .about-card li {{
                font-family: {FONT_SANS};
                font-size: 0.89rem;
                color: {TEXT_PRIMARY};
                line-height: 1.65;
                margin: 0 0 0.4rem 0;
            }}
            .about-card ul {{
                margin: 0;
                padding-left: 1.2rem;
            }}
            .about-card code {{
                background-color: {SIDEBAR_BG};
                color: {TEXT_PRIMARY};
                padding: 0.1rem 0.35rem;
                border-radius: 4px;
                font-size: 0.82rem;
            }}
            .stTabs [data-baseweb="tab-list"] {{
                gap: 0.5rem;
                border-bottom: 1px solid {BORDER_COLOR};
                background-color: transparent;
            }}
            .stTabs [data-baseweb="tab"] {{
                font-family: {FONT_SANS};
                font-size: 0.88rem;
                font-weight: 500;
                color: {TEXT_SECONDARY};
                padding: 0.65rem 0.9rem;
                background-color: transparent !important;
                border-bottom: 2px solid transparent;
                border-radius: 0;
            }}
            .stTabs [data-baseweb="tab"]:hover {{
                color: {TEXT_PRIMARY};
            }}
            .stTabs [aria-selected="true"] {{
                color: {ACCENT} !important;
                border-bottom: 2px solid {ACCENT} !important;
                background-color: transparent !important;
            }}
            .stTabs [data-baseweb="tab-highlight"] {{
                background-color: transparent !important;
            }}
            .stTabs [data-baseweb="tab-border"] {{
                background-color: transparent !important;
            }}
            .stDownloadButton button, .stButton button {{
                font-family: {FONT_SANS};
                font-size: 0.84rem;
                font-weight: 500;
                border: 1px solid {BORDER_COLOR};
                background-color: {SURFACE_COLOR};
                color: {TEXT_PRIMARY};
                border-radius: 6px;
                padding: 0.5rem 1rem;
            }}
            .stDownloadButton button:hover, .stButton button:hover {{
                border-color: {ACCENT};
                color: {ACCENT};
                background-color: {SURFACE_COLOR};
            }}
            .app-footer {{
                margin-top: 2.75rem;
                padding-top: 1.25rem;
                border-top: 1px solid {BORDER_COLOR};
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                align-items: center;
                gap: 0.75rem;
                font-family: {FONT_SANS};
                font-size: 0.8rem;
                color: {TEXT_SECONDARY};
            }}
            .app-footer a {{
                color: {TEXT_PRIMARY};
                text-decoration: none;
                border-bottom: 1px solid {BORDER_COLOR};
                margin-left: 1.15rem;
            }}
            .app-footer a:hover {{
                color: {ACCENT};
                border-bottom-color: {ACCENT};
            }}
            @media (max-width: 900px) {{
                .kpi-grid {{
                    grid-template-columns: repeat(2, minmax(0, 1fr));
                }}
                .about-grid {{
                    grid-template-columns: 1fr;
                }}
            }}
            @media (max-width: 520px) {{
                .kpi-grid {{
                    grid-template-columns: 1fr;
                }}
                .block-container {{
                    padding-top: 1.35rem;
                    padding-left: 0.95rem;
                    padding-right: 0.95rem;
                }}
                .kpi-value {{
                    font-size: 1.55rem;
                }}
                .app-footer a {{
                    margin-left: 0;
                    margin-right: 1.15rem;
                }}
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_chart_theme(fig: go.Figure, title: str, x_title: str, y_title: str, height: int = 390) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family=FONT_SANS, size=14, color=TEXT_PRIMARY),
            x=0,
            xanchor="left",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_SANS, size=11, color=TEXT_PRIMARY),
        height=height,
        margin=dict(l=48, r=20, t=50, b=54),
        xaxis=dict(
            title=dict(text=x_title, font=dict(family=FONT_SANS, size=11, color=TEXT_SECONDARY)),
            gridcolor=GRID_COLOR,
            gridwidth=1,
            linecolor=BORDER_COLOR,
            zeroline=False,
            tickfont=dict(family=FONT_SANS, color=TEXT_SECONDARY, size=10),
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(family=FONT_SANS, size=11, color=TEXT_SECONDARY)),
            gridcolor=GRID_COLOR,
            gridwidth=1,
            linecolor=BORDER_COLOR,
            zeroline=False,
            tickfont=dict(family=FONT_SANS, color=TEXT_SECONDARY, size=10),
        ),
        legend=dict(
            bgcolor="rgba(255,255,255,0.88)",
            bordercolor=BORDER_COLOR,
            borderwidth=1,
            font=dict(family=FONT_SANS, size=10, color=TEXT_PRIMARY),
        ),
        hoverlabel=dict(
            bgcolor=SURFACE_COLOR,
            bordercolor=BORDER_COLOR,
            font=dict(family=FONT_SANS, size=11, color=TEXT_PRIMARY),
        ),
    )
    return fig


def get_cluster_label(cluster_idx: int, n_clusters: int) -> str:
    if n_clusters == 5 and 0 <= cluster_idx < len(DEFAULT_CLUSTER_NAMES):
        return f"Cluster {cluster_idx + 1}: {DEFAULT_CLUSTER_NAMES[cluster_idx]}"
    return f"Cluster {cluster_idx + 1}"


def get_cluster_short_name(cluster_idx: int, n_clusters: int) -> str:
    if n_clusters == 5 and 0 <= cluster_idx < len(DEFAULT_CLUSTER_NAMES):
        return DEFAULT_CLUSTER_NAMES[cluster_idx]
    return f"Cluster {cluster_idx + 1}"


@st.cache_data(show_spinner=False)
def load_csv_from_path(file_path: str) -> pd.DataFrame:
    return pd.read_csv(file_path)


@st.cache_data(show_spinner=False)
def load_csv_from_bytes(file_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def compute_elbow_wcss(
    features: np.ndarray,
    max_k: int,
    init_method: str,
    random_state: int,
) -> pd.DataFrame:
    k_values = list(range(1, max_k + 1))
    wcss_values = []
    for k in k_values:
        model = KMeans(n_clusters=k, init=init_method, random_state=random_state)
        model.fit(features)
        wcss_values.append(float(model.inertia_))

    diffs = [np.nan] + list(np.diff(wcss_values))
    return pd.DataFrame(
        {
            "k": k_values,
            "WCSS": wcss_values,
            "Perubahan WCSS": diffs,
        }
    )


@st.cache_data(show_spinner=False)
def fit_kmeans_model(
    features: np.ndarray,
    n_clusters: int,
    init_method: str,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    model = KMeans(n_clusters=n_clusters, init=init_method, random_state=random_state)
    labels = model.fit_predict(features)
    return labels, model.cluster_centers_, float(model.inertia_)


def build_histogram_figure(
    series: pd.Series,
    bins: int,
    title: str,
    x_title: str,
    bar_color: str,
) -> tuple[go.Figure, dict[str, float | int | str] | None]:
    clean_values = series.dropna().to_numpy(dtype=float)
    if clean_values.size == 0:
        empty_fig = go.Figure()
        apply_chart_theme(empty_fig, title=title, x_title=x_title, y_title="Jumlah", height=320)
        empty_fig.update_layout(showlegend=False)
        return empty_fig, None

    counts, bin_edges = np.histogram(clean_values, bins=bins)
    centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    widths = (bin_edges[1:] - bin_edges[:-1]) * 0.9
    hover_ranges = [f"{bin_edges[i]:.1f} - {bin_edges[i + 1]:.1f}" for i in range(len(counts))]

    peak_idx = int(np.argmax(counts))
    stats: dict[str, float | int | str] = {
        "min": float(np.min(clean_values)),
        "max": float(np.max(clean_values)),
        "mean": float(np.mean(clean_values)),
        "peak_count": int(counts[peak_idx]),
        "peak_range": f"{bin_edges[peak_idx]:.1f}-{bin_edges[peak_idx + 1]:.1f}",
    }

    fig = go.Figure(
        data=[
            go.Bar(
                x=centers,
                y=counts,
                width=widths,
                customdata=hover_ranges,
                marker=dict(color=bar_color, line=dict(color=BG_COLOR, width=0.6)),
                hovertemplate=f"{x_title}: %{{customdata}}<br>Jumlah: %{{y}}<extra></extra>",
            )
        ]
    )
    apply_chart_theme(fig, title=title, x_title=x_title, y_title="Jumlah", height=320)
    fig.update_layout(bargap=0.08, showlegend=False)
    return fig, stats


def build_cluster_summary(clustered_df: pd.DataFrame, effective_k: int) -> pd.DataFrame:
    summary_rows = []
    for i in range(effective_k):
        subset = clustered_df[clustered_df["Cluster"] == i]
        summary_rows.append(
            {
                "Cluster": i,
                "Nama Segmen": get_cluster_short_name(i, effective_k),
                "Jumlah": int(len(subset)),
                "Rata-rata Age": round(float(subset["Age"].mean()), 2) if subset["Age"].notna().any() else np.nan,
                "Rata-rata Income (k$)": round(float(subset[FEATURE_INCOME].mean()), 2) if not subset.empty else np.nan,
                "Rata-rata Spending Score": round(float(subset[FEATURE_SPENDING].mean()), 2) if not subset.empty else np.nan,
            }
        )
    return pd.DataFrame(summary_rows)


def compute_wcss_metrics(elbow_df: pd.DataFrame, effective_k: int, final_wcss: float) -> dict[str, float | None]:
    k1_rows = elbow_df[elbow_df["k"] == 1]
    wcss_k1 = float(k1_rows["WCSS"].iloc[0]) if not k1_rows.empty else final_wcss
    reduction_pct = ((wcss_k1 - final_wcss) / wcss_k1 * 100.0) if wcss_k1 > 0 else 0.0

    prev_rows = elbow_df[elbow_df["k"] == effective_k - 1]
    next_rows = elbow_df[elbow_df["k"] == effective_k + 1]

    prev_drop_abs = None
    prev_drop_pct = None
    if not prev_rows.empty:
        prev_wcss = float(prev_rows["WCSS"].iloc[0])
        prev_drop_abs = prev_wcss - final_wcss
        prev_drop_pct = (prev_drop_abs / prev_wcss * 100.0) if prev_wcss > 0 else 0.0

    next_drop_abs = None
    next_drop_pct = None
    if not next_rows.empty:
        next_wcss = float(next_rows["WCSS"].iloc[0])
        next_drop_abs = final_wcss - next_wcss
        next_drop_pct = (next_drop_abs / final_wcss * 100.0) if final_wcss > 0 else 0.0

    return {
        "wcss_k1": wcss_k1,
        "reduction_pct": reduction_pct,
        "prev_drop_abs": prev_drop_abs,
        "prev_drop_pct": prev_drop_pct,
        "next_drop_abs": next_drop_abs,
        "next_drop_pct": next_drop_pct,
    }


def generate_findings_text(
    clustered_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    effective_k: int,
    effective_max_k: int,
    final_wcss: float,
    wcss_metrics: dict[str, float | None],
) -> str:
    total_rows = len(clustered_df)
    if total_rows == 0 or summary_df.empty:
        return "Belum ada data pelanggan valid untuk dirangkum."

    largest = summary_df.loc[summary_df["Jumlah"].idxmax()]
    largest_pct = float(largest["Jumlah"]) / total_rows * 100.0
    top_spend = summary_df.loc[summary_df["Rata-rata Spending Score"].idxmax()]

    s1 = (
        f"Sebanyak {total_rows:,} pelanggan dibagi menjadi {effective_k} kelompok, dengan kelompok terbesar "
        f"adalah {largest['Nama Segmen']} ({int(largest['Jumlah'])} pelanggan atau {largest_pct:.1f}%) "
        f"dan skor belanja rata-rata tertinggi di {top_spend['Nama Segmen']} "
        f"(pendapatan rata-rata {float(top_spend['Rata-rata Income (k$)']):.1f} k$, "
        f"skor {float(top_spend['Rata-rata Spending Score']):.1f})."
    )

    reduction_pct = float(wcss_metrics["reduction_pct"] or 0.0)
    if wcss_metrics["wcss_k1"] == 0:
        s2 = "Seluruh titik data memiliki nilai yang identik sehingga nilai WCSS bernilai 0,00 di semua pilihan k."
    elif reduction_pct >= 80.0:
        s2 = (
            f"Nilai WCSS turun {reduction_pct:.1f}% dari k = 1 ke k = {effective_k} "
            f"(menjadi {final_wcss:,.2f}), melewati ambang 80% sehingga anggota di tiap kelompok sudah cukup rapat."
        )
    elif reduction_pct >= 60.0:
        s2 = (
            f"Nilai WCSS turun {reduction_pct:.1f}% dari k = 1 ke k = {effective_k} "
            f"(menjadi {final_wcss:,.2f}), cukup baik (ambang 60%-80%), tetapi nilai k di sekitarnya masih layak dibandingkan."
        )
    else:
        s2 = (
            f"Nilai WCSS baru turun {reduction_pct:.1f}% dari k = 1 ke k = {effective_k} "
            f"(menjadi {final_wcss:,.2f}), masih di bawah ambang 60% sehingga sebaran dalam kelompok tergolong lebar."
        )

    prev_drop_pct = wcss_metrics["prev_drop_pct"]
    next_drop_pct = wcss_metrics["next_drop_pct"]
    if prev_drop_pct is not None and next_drop_pct is not None:
        if next_drop_pct < prev_drop_pct * 0.65:
            s3 = (
                f"Penurunan WCSS mulai melandai setelah k = {effective_k}: turun {prev_drop_pct:.1f}% "
                f"dari k sebelumnya, lalu hanya {next_drop_pct:.1f}% saat naik ke k = {effective_k + 1}."
            )
        else:
            s3 = (
                f"Penurunan WCSS masih cukup terasa di atas k = {effective_k}: turun {prev_drop_pct:.1f}% "
                f"dari k sebelumnya dan masih {next_drop_pct:.1f}% lagi saat naik ke k = {effective_k + 1}."
            )
    elif prev_drop_pct is not None:
        s3 = (
            f"Pada batas atas uji Elbow (k = {effective_max_k}), penambahan satu kelompok terakhir "
            f"masih menurunkan WCSS sebesar {prev_drop_pct:.1f}%."
        )
    else:
        inc_min = float(clustered_df[FEATURE_INCOME].min())
        inc_max = float(clustered_df[FEATURE_INCOME].max())
        s3 = f"Rentang pendapatan pelanggan dalam data ini berada di antara {inc_min:.0f} sampai {inc_max:.0f} k$."

    s4 = (
        "Keterbatasannya, pengelompokan hanya memakai dua angka (pendapatan dan skor belanja) tanpa "
        "penyetaraan skala, sehingga usia dan gender tidak ikut memengaruhi pembentukan kelompok."
    )
    return " ".join([s1, s2, s3, s4])


def render_findings_box(text: str) -> None:
    st.markdown(
        f'<div class="findings-box">'
        f'<div class="findings-title">Ringkasan temuan</div>'
        f'<p class="findings-text">{html.escape(text)}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_tab_intro(text: str) -> None:
    st.markdown(f'<p class="tab-intro">{html.escape(text)}</p>', unsafe_allow_html=True)


def render_chart_caption(text: str) -> None:
    st.markdown(f'<p class="chart-caption">{html.escape(text)}</p>', unsafe_allow_html=True)


def render_kpi_cards(items: list[tuple[str, str, str, bool]]) -> None:
    cards_html = []
    for label, value, note, is_accent in items:
        value_cls = "kpi-value accent" if is_accent else "kpi-value"
        cards_html.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="{value_cls}">{html.escape(value)}</div>'
            f'<div class="kpi-note">{html.escape(note)}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="kpi-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def validate_and_prepare_data(df: pd.DataFrame) -> tuple[pd.DataFrame | None, pd.Series | None, str | None]:
    if df.empty:
        return None, None, "File CSV kosong. Pastikan file berisi data pelanggan."

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        return (
            None,
            None,
            f"Kolom wajib tidak ditemukan: {', '.join(missing_cols)}. "
            f"Format yang dibutuhkan: {', '.join(REQUIRED_COLUMNS)}.",
        )

    missing_summary = df[REQUIRED_COLUMNS].isnull().sum()
    prepared = df.copy()
    for numeric_col in ["Age", FEATURE_INCOME, FEATURE_SPENDING]:
        prepared[numeric_col] = pd.to_numeric(prepared[numeric_col], errors="coerce")

    invalid_feature_rows = int(prepared[[FEATURE_INCOME, FEATURE_SPENDING]].isnull().any(axis=1).sum())
    if invalid_feature_rows > 0:
        prepared = prepared.dropna(subset=[FEATURE_INCOME, FEATURE_SPENDING]).reset_index(drop=True)
        st.warning(
            f"{invalid_feature_rows} baris dengan nilai kosong atau bukan angka pada kolom "
            f"'{FEATURE_INCOME}' / '{FEATURE_SPENDING}' dilewati sebelum pemodelan."
        )

    if len(prepared) < 2:
        return None, missing_summary, "Minimal diperlukan 2 baris data valid untuk menjalankan KMeans."

    return prepared, missing_summary, None


def main() -> None:
    inject_styles()

    st.markdown(
        """
        <div class="app-header">
            <h1 class="app-title">Segmentasi Pelanggan Mall (KMeans)</h1>
            <p class="app-subtitle">Pengelompokan pelanggan berdasarkan pendapatan tahunan dan skor belanja menggunakan algoritma KMeans dan metode Elbow.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar: sumber data dan parameter model
    with st.sidebar:
        st.markdown("### Konfigurasi Model")
        st.caption("Nilai awal mengikuti parameter pada notebook Colab.")

        n_clusters = st.slider(
            "Jumlah cluster (k)",
            min_value=2,
            max_value=10,
            value=5,
            step=1,
        )
        max_k = st.slider(
            "Batas maksimum k (Elbow)",
            min_value=5,
            max_value=15,
            value=10,
            step=1,
        )
        init_method = st.selectbox(
            "Metode inisialisasi",
            options=["k-means++", "random"],
            index=0,
        )
        random_state = int(
            st.number_input(
                "random_state",
                min_value=0,
                max_value=99999,
                value=42,
                step=1,
            )
        )
        hist_bins = st.slider(
            "Jumlah bin histogram",
            min_value=5,
            max_value=40,
            value=20,
            step=1,
        )

        st.markdown("---")
        st.markdown("### Sumber Data")
        uploaded_file = st.file_uploader(
            f"Unggah {DEFAULT_CSV_NAME} (opsional jika file tersedia di repo)",
            type=["csv"],
        )

    # Load data: prioritas upload manual, jika tidak ada baca file CSV di root repo
    raw_df = None
    data_source_label = ""
    default_csv_path = Path(DEFAULT_CSV_NAME)

    if uploaded_file is not None:
        try:
            raw_df = load_csv_from_bytes(uploaded_file.getvalue())
            data_source_label = f"Upload: {uploaded_file.name}"
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            st.error(f"Gagal membaca file yang diunggah: {exc}")
            st.stop()
        except Exception as exc:
            st.error(f"Terjadi kesalahan saat memuat CSV: {exc}")
            st.stop()
    elif default_csv_path.exists():
        try:
            raw_df = load_csv_from_path(str(default_csv_path))
            data_source_label = f"Repo: {DEFAULT_CSV_NAME}"
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            st.error(f"Gagal membaca {DEFAULT_CSV_NAME}: {exc}")
            st.stop()
        except Exception as exc:
            st.error(f"Terjadi kesalahan saat membuka {DEFAULT_CSV_NAME}: {exc}")
            st.stop()
    else:
        st.info(
            f"File {DEFAULT_CSV_NAME} tidak ditemukan di root repository. "
            "Silakan unggah file CSV melalui sidebar untuk menjalankan analisis."
        )
        st.stop()

    customer_data, missing_summary, validation_error = validate_and_prepare_data(raw_df)
    if validation_error or customer_data is None or missing_summary is None:
        st.error(validation_error or "Data tidak valid.")
        st.stop()

    # Penyesuaian aman bila jumlah baris data lebih kecil dari parameter k/max_k
    max_allowed_k = len(customer_data)
    effective_k = min(n_clusters, max_allowed_k)
    effective_max_k = min(max(max_k, effective_k), max_allowed_k)
    if effective_k != n_clusters:
        st.warning(f"Jumlah cluster disesuaikan ke {effective_k} karena jumlah baris valid adalah {max_allowed_k}.")

    # Fitur sesuai notebook: Annual Income (k$) dan Spending Score (1-100) tanpa scaling
    x_features = customer_data[[FEATURE_INCOME, FEATURE_SPENDING]].to_numpy(dtype=float)

    elbow_df = compute_elbow_wcss(
        features=x_features,
        max_k=effective_max_k,
        init_method=init_method,
        random_state=random_state,
    )
    y_kmeans, centroids, final_wcss = fit_kmeans_model(
        features=x_features,
        n_clusters=effective_k,
        init_method=init_method,
        random_state=random_state,
    )

    clustered_df = customer_data.copy()
    clustered_df["Cluster"] = y_kmeans
    clustered_df["Segment"] = [get_cluster_short_name(int(c), effective_k) for c in y_kmeans]

    summary_df = build_cluster_summary(clustered_df, effective_k)
    wcss_metrics = compute_wcss_metrics(elbow_df, effective_k, final_wcss)
    total_missing = int(missing_summary.sum())

    # Baris kartu KPI (metrik utama dari notebook)
    render_kpi_cards(
        [
            ("Total Pelanggan", f"{len(clustered_df):,}", data_source_label, False),
            ("Jumlah Cluster (k)", str(effective_k), f"init: {init_method}", True),
            ("WCSS (Inertia)", f"{final_wcss:,.2f}", f"random_state: {random_state}", False),
            ("Missing Values", str(total_missing), "Total nilai kosong awal", False),
        ]
    )

    findings_text = generate_findings_text(
        clustered_df=clustered_df,
        summary_df=summary_df,
        effective_k=effective_k,
        effective_max_k=effective_max_k,
        final_wcss=final_wcss,
        wcss_metrics=wcss_metrics,
    )
    render_findings_box(findings_text)

    with st.expander("Apa arti istilah ini?"):
        st.markdown(
            """
- **KMeans**: Metode untuk membagi data ke beberapa kelompok sehingga pelanggan yang polanya mirip berada di kelompok yang sama.
- **Cluster (k)**: Jumlah kelompok yang dibentuk oleh model. Misalnya `k = 5` berarti seluruh pelanggan dibagi menjadi 5 segmen.
- **Centroid**: Titik tengah tiap kelompok yang dihitung dari rata-rata posisi anggotanya, ditandai simbol bintang di grafik sebaran.
- **WCSS (Inertia)**: Ukuran seberapa menyebar data di dalam tiap kelompok. Makin kecil nilainya, makin rapat anggota di kelompoknya.
- **Metode Elbow**: Cara visual untuk memilih nilai `k` dengan mencari titik saat penurunan WCSS mulai melandai seperti siku tangan.
- **k-means++ dan random_state**: `k-means++` memilih titik awal kelompok agar lebih stabil, sedangkan `random_state` mengunci acakan supaya hasilnya sama saat dijalankan ulang.
- **Spending Score (1-100)**: Angka pada data yang menunjukkan seberapa aktif pelanggan berbelanja. Makin tinggi berarti aktivitas belanjanya makin besar.
            """
        )

    tab_main, tab_eval, tab_raw, tab_about = st.tabs(
        [
            ":material/scatter_plot: Hasil utama",
            ":material/show_chart: Evaluasi",
            ":material/table_chart: Data mentah",
            ":material/info: Tentang project",
        ]
    )

    # TAB 1: HASIL UTAMA
    with tab_main:
        render_tab_intro(
            "Halaman ini menampilkan pembagian pelanggan ke beberapa kelompok berdasarkan pendapatan dan skor belanja. "
            "Setiap titik mewakili satu pelanggan, dan titik yang berdekatan berarti memiliki pola belanja serupa."
        )
        st.markdown('<div class="section-label">Sebaran Segmen Pelanggan</div>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-desc">Hasil pengelompokan KMeans berdasarkan Annual Income (k$) dan Spending Score (1-100) beserta titik centroid.</p>',
            unsafe_allow_html=True,
        )

        scatter_fig = go.Figure()
        for i in range(effective_k):
            subset = clustered_df[clustered_df["Cluster"] == i]
            color = PALETTE_3[i % len(PALETTE_3)]
            symbol = MARKER_SYMBOLS[i % len(MARKER_SYMBOLS)]
            label = get_cluster_label(i, effective_k)

            custom_data = np.column_stack(
                [
                    subset["CustomerID"].astype(str).to_numpy(),
                    subset["Gender"].astype(str).to_numpy(),
                    subset["Age"].to_numpy(),
                    np.full(len(subset), label),
                ]
            )

            scatter_fig.add_trace(
                go.Scatter(
                    x=subset[FEATURE_INCOME],
                    y=subset[FEATURE_SPENDING],
                    mode="markers",
                    name=label,
                    marker=dict(
                        size=8.5,
                        color=color,
                        symbol=symbol,
                        opacity=0.88,
                        line=dict(color=SURFACE_COLOR, width=0.8),
                    ),
                    customdata=custom_data,
                    hovertemplate=(
                        "<b>%{customdata[3]}</b><br>"
                        "CustomerID: %{customdata[0]}<br>"
                        "Gender: %{customdata[1]} | Age: %{customdata[2]}<br>"
                        "Income: %{x} k$<br>"
                        "Spending Score: %{y}<extra></extra>"
                    ),
                )
            )

        scatter_fig.add_trace(
            go.Scatter(
                x=centroids[:, 0],
                y=centroids[:, 1],
                mode="markers",
                name="Centroids",
                marker=dict(
                    size=15,
                    color=SURFACE_COLOR,
                    symbol="star",
                    line=dict(color=ACCENT, width=1.9),
                ),
                hovertemplate=(
                    "<b>Centroid</b><br>"
                    "Income: %{x:.2f} k$<br>"
                    "Spending Score: %{y:.2f}<extra></extra>"
                ),
            )
        )

        apply_chart_theme(
            scatter_fig,
            title=f"Customer Segments - KMeans (k={effective_k})",
            x_title=FEATURE_INCOME,
            y_title=FEATURE_SPENDING,
            height=460,
        )
        scatter_fig.update_layout(
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0,
            ),
            margin=dict(l=48, r=20, t=92, b=52),
        )
        st.plotly_chart(scatter_fig, use_container_width=True)

        largest_cluster = summary_df.loc[summary_df["Jumlah"].idxmax()]
        max_cent_inc_idx = int(np.argmax(centroids[:, 0]))
        max_cent_spd_idx = int(np.argmax(centroids[:, 1]))
        max_cent_inc_name = get_cluster_short_name(max_cent_inc_idx, effective_k)
        max_cent_spd_name = get_cluster_short_name(max_cent_spd_idx, effective_k)
        if max_cent_inc_idx == max_cent_spd_idx:
            render_chart_caption(
                f"Kelompok terbesar adalah {largest_cluster['Nama Segmen']} ({int(largest_cluster['Jumlah'])} pelanggan), "
                f"sedangkan centroid dengan pendapatan dan skor belanja tertinggi berada di {max_cent_inc_name} "
                f"({centroids[max_cent_inc_idx, 0]:.1f} k$, skor {centroids[max_cent_inc_idx, 1]:.1f})."
            )
        else:
            render_chart_caption(
                f"Kelompok terbesar adalah {largest_cluster['Nama Segmen']} ({int(largest_cluster['Jumlah'])} pelanggan); "
                f"centroid pendapatan tertinggi ada di {max_cent_inc_name} ({centroids[max_cent_inc_idx, 0]:.1f} k$) "
                f"dan skor belanja tertinggi di {max_cent_spd_name} ({centroids[max_cent_spd_idx, 1]:.1f})."
            )

        col_inc, col_spd = st.columns(2)

        with col_inc:
            max_income = summary_df["Rata-rata Income (k$)"].max()
            bar_colors_inc = [ACCENT if v == max_income else BROWN for v in summary_df["Rata-rata Income (k$)"]]
            inc_fig = go.Figure(
                data=[
                    go.Bar(
                        x=summary_df["Nama Segmen"],
                        y=summary_df["Rata-rata Income (k$)"],
                        marker=dict(color=bar_colors_inc, line=dict(color=BG_COLOR, width=0.6)),
                        text=summary_df["Rata-rata Income (k$)"].map(lambda v: f"{v:.1f}"),
                        textposition="outside",
                        textfont=dict(family=FONT_SANS, size=10, color=TEXT_PRIMARY),
                        hovertemplate="Segmen: %{x}<br>Rata-rata Income: %{y:.2f} k$<extra></extra>",
                    )
                ]
            )
            apply_chart_theme(
                inc_fig,
                title="Rata-rata Annual Income per Cluster",
                x_title="Cluster",
                y_title=FEATURE_INCOME,
                height=340,
            )
            inc_fig.update_layout(showlegend=False, xaxis=dict(tickangle=-18))
            st.plotly_chart(inc_fig, use_container_width=True)

            top_inc_row = summary_df.loc[summary_df["Rata-rata Income (k$)"].idxmax()]
            low_inc_row = summary_df.loc[summary_df["Rata-rata Income (k$)"].idxmin()]
            inc_gap = float(top_inc_row["Rata-rata Income (k$)"]) - float(low_inc_row["Rata-rata Income (k$)"])
            render_chart_caption(
                f"Rata-rata pendapatan tertinggi ada di {top_inc_row['Nama Segmen']} ({float(top_inc_row['Rata-rata Income (k$)']):.1f} k$) "
                f"dan terendah di {low_inc_row['Nama Segmen']} ({float(low_inc_row['Rata-rata Income (k$)']):.1f} k$), selisih {inc_gap:.1f} k$."
            )

        with col_spd:
            max_spending = summary_df["Rata-rata Spending Score"].max()
            bar_colors_spd = [ACCENT if v == max_spending else BROWN for v in summary_df["Rata-rata Spending Score"]]
            spd_fig = go.Figure(
                data=[
                    go.Bar(
                        x=summary_df["Nama Segmen"],
                        y=summary_df["Rata-rata Spending Score"],
                        marker=dict(color=bar_colors_spd, line=dict(color=BG_COLOR, width=0.6)),
                        text=summary_df["Rata-rata Spending Score"].map(lambda v: f"{v:.1f}"),
                        textposition="outside",
                        textfont=dict(family=FONT_SANS, size=10, color=TEXT_PRIMARY),
                        hovertemplate="Segmen: %{x}<br>Rata-rata Spending Score: %{y:.2f}<extra></extra>",
                    )
                ]
            )
            apply_chart_theme(
                spd_fig,
                title="Rata-rata Spending Score per Cluster",
                x_title="Cluster",
                y_title=FEATURE_SPENDING,
                height=340,
            )
            spd_fig.update_layout(showlegend=False, xaxis=dict(tickangle=-18))
            st.plotly_chart(spd_fig, use_container_width=True)

            top_spd_row = summary_df.loc[summary_df["Rata-rata Spending Score"].idxmax()]
            low_spd_row = summary_df.loc[summary_df["Rata-rata Spending Score"].idxmin()]
            spd_gap = float(top_spd_row["Rata-rata Spending Score"]) - float(low_spd_row["Rata-rata Spending Score"])
            render_chart_caption(
                f"Rata-rata skor belanja tertinggi ada di {top_spd_row['Nama Segmen']} ({float(top_spd_row['Rata-rata Spending Score']):.1f}) "
                f"dan terendah di {low_spd_row['Nama Segmen']} ({float(low_spd_row['Rata-rata Spending Score']):.1f}), selisih {spd_gap:.1f} poin."
            )

        st.markdown('<div class="section-label">Ringkasan Profil Cluster</div>', unsafe_allow_html=True)
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        dl_col1, dl_col2 = st.columns([1, 1])
        with dl_col1:
            st.download_button(
                label=":material/download: Unduh hasil segmentasi (CSV)",
                data=clustered_df.to_csv(index=False).encode("utf-8"),
                file_name="hasil_segmentasi_pelanggan.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with dl_col2:
            st.download_button(
                label=":material/download: Unduh ringkasan cluster (CSV)",
                data=summary_df.to_csv(index=False).encode("utf-8"),
                file_name="ringkasan_cluster.csv",
                mime="text/csv",
                use_container_width=True,
            )

    # TAB 2: EVALUASI
    with tab_eval:
        render_tab_intro(
            "Halaman ini membantu memeriksa apakah jumlah kelompok yang dipilih sudah pas sekaligus melihat sebaran dasar data pelanggan. "
            "Cari titik saat kurva WCSS mulai melandai, lalu bandingkan komposisi gender, usia, dan pendapatan."
        )
        st.markdown('<div class="section-label">Metode Elbow (WCSS)</div>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-desc">Evaluasi nilai WCSS (inertia) untuk menentukan jumlah cluster optimal. Titik k yang aktif ditandai warna terracotta.</p>',
            unsafe_allow_html=True,
        )

        selected_row = elbow_df[elbow_df["k"] == effective_k]
        elbow_fig = go.Figure()
        elbow_fig.add_trace(
            go.Scatter(
                x=elbow_df["k"],
                y=elbow_df["WCSS"],
                mode="lines+markers",
                name="WCSS",
                line=dict(color=BROWN, width=1.8, dash="dash"),
                marker=dict(size=7, color=BROWN, line=dict(color=SURFACE_COLOR, width=0.8)),
                hovertemplate="k = %{x}<br>WCSS: %{y:,.2f}<extra></extra>",
            )
        )
        if not selected_row.empty:
            elbow_fig.add_trace(
                go.Scatter(
                    x=selected_row["k"],
                    y=selected_row["WCSS"],
                    mode="markers",
                    name=f"k dipilih ({effective_k})",
                    marker=dict(size=12, color=ACCENT, line=dict(color=SURFACE_COLOR, width=1.4)),
                    hovertemplate="k dipilih = %{x}<br>WCSS: %{y:,.2f}<extra></extra>",
                )
            )
            elbow_fig.add_vline(
                x=effective_k,
                line_width=1,
                line_dash="dot",
                line_color=ACCENT,
                opacity=0.65,
            )

        apply_chart_theme(
            elbow_fig,
            title="Elbow Method",
            x_title="Number of Clusters (k)",
            y_title="WCSS (Inertia)",
            height=360,
        )
        elbow_fig.update_xaxes(dtick=1)
        st.plotly_chart(elbow_fig, use_container_width=True)

        prev_drop_pct = wcss_metrics["prev_drop_pct"]
        next_drop_pct = wcss_metrics["next_drop_pct"]
        elbow_parts = [
            f"Pada k = {effective_k}, nilai WCSS adalah {final_wcss:,.2f} (turun {float(wcss_metrics['reduction_pct'] or 0.0):.1f}% dari k = 1)"
        ]
        if prev_drop_pct is not None:
            elbow_parts.append(f"turun {prev_drop_pct:.1f}% dari k sebelumnya")
        if next_drop_pct is not None:
            elbow_parts.append(f"lalu turun {next_drop_pct:.1f}% lagi saat k = {effective_k + 1}")
        render_chart_caption(", ".join(elbow_parts) + ".")

        st.dataframe(
            elbow_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "k": st.column_config.NumberColumn("k", format="%d"),
                "WCSS": st.column_config.NumberColumn("WCSS", format="%.2f"),
                "Perubahan WCSS": st.column_config.NumberColumn("Perubahan WCSS", format="%.2f"),
            },
        )

        smallest_row = summary_df.loc[summary_df["Jumlah"].idxmin()]
        largest_row_eval = summary_df.loc[summary_df["Jumlah"].idxmax()]
        total_eval = len(clustered_df)
        smallest_pct = float(smallest_row["Jumlah"]) / total_eval * 100.0 if total_eval > 0 else 0.0
        largest_pct_eval = float(largest_row_eval["Jumlah"]) / total_eval * 100.0 if total_eval > 0 else 0.0
        st.markdown(
            f"""
            <div class="guide-box">
                <h4>Cara membaca</h4>
                <ul>
                    <li>Cek apakah garis WCSS mulai melandai di k = {effective_k}; jika masih turun tajam di kanan titik aktif, coba tambah jumlah cluster di sidebar.</li>
                    <li>Pastikan ukuran kelompok seimbang: saat ini kelompok terkecil berisi {int(smallest_row['Jumlah'])} pelanggan ({smallest_pct:.1f}%) dan terbesar {int(largest_row_eval['Jumlah'])} pelanggan ({largest_pct_eval:.1f}%).</li>
                    <li>Uji ulang dengan nilai random_state atau metode inisialisasi berbeda di sidebar; jika pola pembagiannya mirip, hasilnya cukup stabil.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-label">Distribusi Fitur Data</div>', unsafe_allow_html=True)
        dist_col1, dist_col2, dist_col3 = st.columns(3)

        with dist_col1:
            gender_counts = clustered_df["Gender"].value_counts()
            gender_colors = [ACCENT if idx == 0 else BROWN for idx in range(len(gender_counts))]
            gender_fig = go.Figure(
                data=[
                    go.Bar(
                        x=gender_counts.index.astype(str),
                        y=gender_counts.values,
                        marker=dict(color=gender_colors, line=dict(color=BG_COLOR, width=0.6)),
                        text=gender_counts.values,
                        textposition="outside",
                        textfont=dict(family=FONT_SANS, size=10, color=TEXT_PRIMARY),
                        hovertemplate="Gender: %{x}<br>Jumlah: %{y}<extra></extra>",
                    )
                ]
            )
            apply_chart_theme(
                gender_fig,
                title="Gender Distribution",
                x_title="Gender",
                y_title="Count",
                height=320,
            )
            gender_fig.update_layout(showlegend=False)
            st.plotly_chart(gender_fig, use_container_width=True)

            total_gender = int(gender_counts.sum())
            if len(gender_counts) >= 2 and total_gender > 0:
                g1_name, g1_val = str(gender_counts.index[0]), int(gender_counts.iloc[0])
                g2_name, g2_val = str(gender_counts.index[1]), int(gender_counts.iloc[1])
                render_chart_caption(
                    f"Kategori terbanyak adalah {g1_name} ({g1_val} pelanggan, {g1_val / total_gender * 100.0:.1f}%), "
                    f"diikuti {g2_name} ({g2_val} pelanggan, {g2_val / total_gender * 100.0:.1f}%)."
                )
            elif len(gender_counts) == 1:
                g1_name, g1_val = str(gender_counts.index[0]), int(gender_counts.iloc[0])
                render_chart_caption(f"Seluruh {g1_val} pelanggan berada pada kategori {g1_name}.")
            else:
                render_chart_caption("Tidak ada data gender valid untuk dirangkum.")

        with dist_col2:
            age_fig, age_stats = build_histogram_figure(
                series=clustered_df["Age"],
                bins=hist_bins,
                title="Age Distribution",
                x_title="Age",
                bar_color=BROWN,
            )
            st.plotly_chart(age_fig, use_container_width=True)

            if age_stats is not None:
                render_chart_caption(
                    f"Usia pelanggan berada di rentang {age_stats['min']:.0f}-{age_stats['max']:.0f} tahun "
                    f"(rata-rata {age_stats['mean']:.1f} tahun), paling banyak di {age_stats['peak_range']} tahun ({age_stats['peak_count']} pelanggan)."
                )
            else:
                render_chart_caption("Tidak ada data usia numerik yang valid pada file ini.")

        with dist_col3:
            income_hist_fig, income_stats = build_histogram_figure(
                series=clustered_df[FEATURE_INCOME],
                bins=hist_bins,
                title="Annual Income Distribution",
                x_title=FEATURE_INCOME,
                bar_color=WARM_SAND,
            )
            st.plotly_chart(income_hist_fig, use_container_width=True)

            if income_stats is not None:
                render_chart_caption(
                    f"Pendapatan berkisar {income_stats['min']:.0f}-{income_stats['max']:.0f} k$ "
                    f"(rata-rata {income_stats['mean']:.1f} k$), terbanyak di rentang {income_stats['peak_range']} k$ ({income_stats['peak_count']} pelanggan)."
                )
            else:
                render_chart_caption("Tidak ada data pendapatan numerik yang valid pada file ini.")

    # TAB 3: DATA MENTAH
    with tab_raw:
        render_tab_intro(
            "Halaman ini menampilkan daftar lengkap pelanggan beserta label kelompok yang diberikan oleh model. "
            "Gunakan filter di bawah untuk menyaring baris tertentu atau memeriksa jumlah data yang kosong."
        )
        st.markdown('<div class="section-label">Filter & Tabel Data</div>', unsafe_allow_html=True)
        filter_col1, filter_col2 = st.columns(2)

        with filter_col1:
            gender_options = sorted(clustered_df["Gender"].dropna().astype(str).unique().tolist())
            selected_genders = st.multiselect(
                "Filter Gender",
                options=gender_options,
                default=gender_options,
            )
        with filter_col2:
            cluster_options = list(range(effective_k))
            selected_clusters = st.multiselect(
                "Filter Cluster",
                options=cluster_options,
                default=cluster_options,
                format_func=lambda c: get_cluster_label(c, effective_k),
            )

        filtered_df = clustered_df[
            clustered_df["Gender"].astype(str).isin(selected_genders)
            & clustered_df["Cluster"].isin(selected_clusters)
        ]

        st.caption(f"Menampilkan {len(filtered_df):,} dari {len(clustered_df):,} baris data.")
        st.dataframe(filtered_df, use_container_width=True, hide_index=True)

        st.download_button(
            label=":material/download: Unduh data terfilter (CSV)",
            data=filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="data_pelanggan_terfilter.csv",
            mime="text/csv",
        )

        st.markdown('<div class="section-label">Pemeriksaan Kualitas Data</div>', unsafe_allow_html=True)
        q_col1, q_col2 = st.columns(2)
        with q_col1:
            missing_df = missing_summary.rename_axis("Kolom").reset_index(name="Missing Values")
            st.dataframe(missing_df, use_container_width=True, hide_index=True)
        with q_col2:
            gender_table = (
                raw_df["Gender"]
                .value_counts(dropna=False)
                .rename_axis("Gender")
                .reset_index(name="Jumlah")
            )
            st.dataframe(gender_table, use_container_width=True, hide_index=True)

    # TAB 4: TENTANG PROJECT
    with tab_about:
        render_tab_intro(
            "Halaman ini merangkum tujuan analisis, data yang dipakai, cara kerja model, dan keterbatasannya secara singkat. "
            "Baca bagian keterbatasan agar hasil pengelompokan tidak salah ditafsirkan."
        )
        st.markdown(
            """
            <div class="about-grid">
                <div class="about-card">
                    <h4>Tujuan</h4>
                    <p>Mengelompokkan pelanggan mall ke dalam beberapa segmen berdasarkan tingkat pendapatan tahunan dan skor belanja, sehingga pola distribusi pelanggan mudah diamati secara interaktif.</p>
                </div>
                <div class="about-card">
                    <h4>Data</h4>
                    <p>Dataset <code>Mall_Customers.csv</code> dengan kolom <code>CustomerID</code>, <code>Gender</code>, <code>Age</code>, <code>Annual Income (k$)</code>, dan <code>Spending Score (1-100)</code>. Aplikasi membaca file dari root repo atau dari unggahan CSV pengguna.</p>
                </div>
                <div class="about-card">
                    <h4>Metode</h4>
                    <ul>
                        <li>Seleksi dua fitur numerik: <code>Annual Income (k$)</code> dan <code>Spending Score (1-100)</code>.</li>
                        <li>Evaluasi jumlah cluster memakai metode Elbow berdasarkan nilai WCSS (inertia) untuk rentang <code>k = 1</code> sampai batas maksimum.</li>
                        <li>Pelatihan model <code>KMeans</code> dengan default <code>n_clusters=5</code>, <code>init='k-means++'</code>, dan <code>random_state=42</code>.</li>
                    </ul>
                </div>
                <div class="about-card">
                    <h4>Keterbatasan</h4>
                    <ul>
                        <li>Fitur tidak melalui tahap standarisasi (<code>StandardScaler</code>) mengikuti implementasi notebook asli.</li>
                        <li>Pemetaan nama segmen default hanya berlaku saat <code>k=5</code> dan urutan label mengikuti indeks cluster dari notebook (bergantung pada <code>random_state</code>).</li>
                        <li>Model hanya memakai dua variabel, sehingga usia dan gender tidak memengaruhi proses pembentukan cluster.</li>
                        <li>Fitur simpan model lokal (<code>joblib.dump</code>) dihapus karena tidak diperlukan di lingkungan Streamlit Cloud.</li>
                    </ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="app-footer">
            <span>Segmentasi Pelanggan - KMeans &bull; Streamlit + Plotly</span>
            <div>
                <a href="https://github.com/username" target="_blank" rel="noopener noreferrer">GitHub</a>
                <a href="https://linkedin.com/in/username" target="_blank" rel="noopener noreferrer">LinkedIn</a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
