import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# =============================
# Konfigurasi Halaman
# =============================
st.set_page_config(
    page_title="Simulator Euler",
    layout="wide",
)

# =============================
# CSS Kustom - Tema Dark Modern
# =============================
custom_css = """
<style>
    /* Global */
    body {
        background-color: #0E1117 !important;
        color: #E4E6EB !important;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at top left, #1b2230 0, #0E1117 45%, #05070c 100%);
        color: #E4E6EB;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: rgba(10, 12, 20, 0.95);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(18px);
    }

    /* Card / Container */
    .glass-card {
        background: rgba(15, 17, 26, 0.85);
        border-radius: 18px;
        padding: 1.25rem 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 18px 45px rgba(0, 0, 0, 0.55);
        backdrop-filter: blur(26px);
    }

    .glass-header {
        background: linear-gradient(120deg, rgba(0, 255, 255, 0.10), rgba(255, 0, 92, 0.08));
        border-radius: 18px;
        padding: 1.25rem 1.5rem;
        border: 1px solid rgba(0, 255, 255, 0.25);
        box-shadow: 0 16px 40px rgba(0, 0, 0, 0.65);
        backdrop-filter: blur(22px);
    }

    h1, h2, h3, h4 {
        color: #F5F7FB;
        letter-spacing: 0.03em;
    }

    /* Accent text */
    .accent-cyan {
        color: #00E5FF;
    }

    .accent-red {
        color: #FF4B6E;
    }

    /* Metric badges */
    .metric-badge {
        border-radius: 999px;
        padding: 0.35rem 0.9rem;
        font-size: 0.8rem;
        border: 1px solid rgba(255, 255, 255, 0.16);
        background: radial-gradient(circle at top, rgba(0, 229, 255, 0.22), rgba(15, 17, 26, 0.85));
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
    }

    /* Tables */
    .dataframe tbody tr:hover {
        background-color: rgba(0, 229, 255, 0.12);
    }
</style>
"""

st.markdown(custom_css, unsafe_allow_html=True)

# =============================
# Fungsi Backend
# =============================

def euler_simulation(y0: float, t_start: float, t_end: float, h: float, r: float):
    """Simulasi metode Euler eksplisit untuk dG/dt = r * G.

    Parameters
    ----------
    y0 : float
        Nilai awal (GDP awal).
    t_start : float
        Waktu awal (misal tahun awal).
    t_end : float
        Waktu akhir (misal tahun akhir).
    h : float
        Step size (ukuran langkah waktu).
    r : float
        Laju pertumbuhan.

    Returns
    -------
    t_values : np.ndarray
        Array waktu.
    g_values : np.ndarray
        Array hasil prediksi GDP.
    """
    if h <= 0:
        raise ValueError("Step size (h) harus lebih besar dari 0.")

    n_steps = int(np.floor((t_end - t_start) / h))
    t_values = np.linspace(t_start, t_start + n_steps * h, n_steps + 1)
    g_values = np.zeros_like(t_values)

    g_values[0] = y0
    for i in range(n_steps):
        g_values[i + 1] = g_values[i] + h * (r * g_values[i])

    return t_values, g_values


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Menghitung Root Mean Squared Error (RMSE)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError("Panjang vektor aktual dan prediksi harus sama untuk RMSE.")
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


@st.cache_data
def load_data():
    try:
        df = pd.read_csv('top_six_economies.csv')
        # Pastikan menggunakan 'Country Name' sesuai header di CSV
        df_us = df[df['Country Name'] == 'United States'].sort_values('Year')
        return df_us
    except FileNotFoundError:
        st.error("File 'top_six_economies.csv' tidak ditemukan.")
        return pd.DataFrame() # Return empty DF to avoid crash


# =============================
# Load Data
# =============================

df_us = load_data()

# Cari kolom GDP secara heuristik
possible_gdp_cols = [
    "GDP",
    "GDP_USD",
    "GDP (current US$)",
    "gdp",
]

gdp_col = None
for col in possible_gdp_cols:
    if col in df_us.columns:
        gdp_col = col
        break

if gdp_col is None:
    # Jika tidak ditemukan, ambil kolom numerik terakhir sebagai fallback
    num_cols = df_us.select_dtypes(include=["number"]).columns
    if len(num_cols) == 0:
        raise ValueError("Tidak ditemukan kolom numerik untuk GDP dalam dataset.")
    gdp_col = num_cols[-1]


# =============================
# Sidebar - Konfigurasi Parameter
# =============================
with st.sidebar:
    st.markdown("<h2>🎛️ Konfigurasi Parameter</h2>", unsafe_allow_html=True)
    st.write("Atur parameter model pertumbuhan ekonomi berbasis metode Euler.")

    # Laju pertumbuhan (r)
    r_value = st.slider(
        "Laju Pertumbuhan (r)",
        min_value=-0.02,
        max_value=0.08,
        value=0.025,
        step=0.005,
        help="Nilai positif menunjukkan pertumbuhan, nilai negatif menunjukkan kontraksi."
    )

    # Step size (h)
    h_value = st.slider(
        "Step Size (h)",
        min_value=0.1,
        max_value=2.0,
        value=1.0,
        step=0.1,
        help="Semakin kecil h, semakin halus dan akurat simulasi, namun jumlah iterasi bertambah."
    )

    st.markdown("---")

    st.markdown("**Skenario Analisis Sensitivitas**")
    optimis_multiplier = st.slider(
        "Faktor Optimis (×r)", 1.0, 3.0, 1.5, 0.1,
        help="Pengali untuk skenario laju pertumbuhan optimis."
    )
    pesimis_multiplier = st.slider(
        "Faktor Pesimis (×r)", 0.1, 1.0, 0.6, 0.1,
        help="Pengali untuk skenario laju pertumbuhan pesimis."
    )


# =============================
# Header Utama
# =============================

header_col1, header_col2 = st.columns([2, 1])
with header_col1:
    st.markdown(
        r"""<div class="glass-header">
        <h1>Simulator Euler untuk Pertumbuhan Ekonomi <span class="accent-cyan">Amerika Serikat</span></h1>
        <p>
        Aplikasi ini mensimulasikan dinamika Produk Domestik Bruto (GDP) Amerika Serikat
        menggunakan pendekatan numerik <strong>Metode Euler</strong> pada persamaan diferensial
        orde pertama \(\frac{dG}{dt} = r G\).
        </p>
        </div>""",
        unsafe_allow_html=True,
    )

with header_col2:
    latest_year = int(df_us["Year"].max()) if "Year" in df_us.columns else None
    latest_gdp = float(df_us[gdp_col].iloc[-1])
    earliest_year = int(df_us["Year"].min()) if "Year" in df_us.columns else None

    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<div class='metric-badge'>📈 Data historis Amerika Serikat</div>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    if latest_year is not None and earliest_year is not None:
        st.markdown(f"**Rentang tahun data:** {earliest_year}–{latest_year}")
    st.markdown(f"**Nilai GDP terakhir (data):** {latest_gdp:,.2f}")
    st.markdown(f"**Laju pertumbuhan (r) saat ini:** <span class='accent-cyan'>{r_value:.3f}</span>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


# =============================
# Persiapan Data untuk Simulasi
# =============================

years = df_us["Year"].to_numpy() if "Year" in df_us.columns else np.arange(len(df_us))
actual_gdp = df_us[gdp_col].to_numpy(dtype=float)

# Gunakan tahun terawal & terakhir sebagai domain waktu
if len(years) < 2:
    st.error("Dataset tidak memiliki cukup titik waktu untuk dilakukan simulasi.")
    st.stop()


# Simulasi Euler (baseline)
G0 = float(actual_gdp[0])

# Kita gunakan domain tahun aktual secara eksplisit sebagai grid waktu,
# sehingga h secara konseptual akan mempengaruhi jumlah langkah internal jika ingin
# diperluas. Namun untuk menjaga kesesuaian dengan data tahunan, kita gunakan h = 1
# untuk sinkron dengan data historis dalam perbandingan RMSE.

# Akan tetapi tetap gunakan h_value untuk ilustrasi internal (misalnya memplot kurva halus).

# Simulasi kurva halus pada grid fraksional
fine_t, fine_g = euler_simulation(
    y0=G0,
    t_start=float(years[0]),
    t_end=float(years[-1]),
    h=h_value,
    r=r_value,
)

# Untuk RMSE terhadap titik tahunan, evaluasi Euler tepat pada titik tahunan
# dengan h = 1.0 (step per tahun) agar jumlah titik sama dengan data.
coarse_t, coarse_g = euler_simulation(
    y0=G0,
    t_start=float(years[0]),
    t_end=float(years[-1]),
    h=1.0,
    r=r_value,
)

# Pastikan jumlah titik cocok dengan jumlah tahun
if len(coarse_t) != len(years):
    # Jika tidak cocok (misalnya selisih karena pembulatan), lakukan interpolasi
    baseline_pred = np.interp(years, coarse_t, coarse_g)
else:
    baseline_pred = coarse_g

baseline_rmse = rmse(actual_gdp, baseline_pred)
residuals = actual_gdp - baseline_pred


# =============================
# Layout Utama
# =============================

st.markdown("<br>", unsafe_allow_html=True)
main_col1, main_col2 = st.columns([2, 1])

with main_col1:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("Deskripsi Singkat Metode Euler")
    st.markdown(
        r"""
        Metode Euler merupakan salah satu skema numerik paling sederhana untuk
        menyelesaikan persamaan diferensial biasa (ODE). Untuk persamaan
        \(\frac{dG}{dt} = r G\), skema eksplisit Euler dituliskan sebagai:

        $$G_{k+1} = G_k + h \cdot (r \cdot G_k)$$

        di mana \(h\) adalah ukuran langkah (step size). Nilai \(h\) yang lebih
        kecil umumnya menghasilkan pendekatan yang lebih akurat, namun
        membutuhkan lebih banyak langkah komputasi.
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)

with main_col2:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("Ringkasan Kuantitatif")
    st.metric("RMSE antara data historis dan simulasi Euler", f"{baseline_rmse:,.2f}")
    st.write("Nilai RMSE yang lebih kecil menunjukkan kesesuaian yang lebih baik antara model dan data aktual.")
    st.markdown("</div>", unsafe_allow_html=True)


# =============================
# Visualisasi 1: Data Historis vs Prediksi Euler
# =============================

st.markdown("<br>", unsafe_allow_html=True)
plot1_col = st.container()

with plot1_col:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("Perbandingan Data Historis dan Prediksi Euler")

    sns.set_style("darkgrid")
    plt.style.use("dark_background")

    fig, ax = plt.subplots(figsize=(10, 5))

    # Data historis
    ax.plot(years, actual_gdp, color="#00E5FF", linewidth=2.2, label="Data Historis (GDP)")

    # Prediksi Euler (dipetakan ke tahun)
    ax.plot(years, baseline_pred, color="#FF4B6E", linestyle="--", linewidth=2.0, label="Prediksi Euler (Baseline)")

    # Area error
    ax.fill_between(years, actual_gdp, baseline_pred, color="#FF4B6E", alpha=0.18, label="Area Error")

    ax.set_xlabel("Tahun")
    ax.set_ylabel("GDP")
    ax.set_title("Data Historis vs Prediksi Metode Euler", fontsize=13)
    ax.legend()

    st.pyplot(fig)
    st.caption("Grafik utama yang memperlihatkan kesesuaian antara jalur historis GDP dan hasil simulasi metode Euler.")
    st.markdown("</div>", unsafe_allow_html=True)


# =============================
# Visualisasi 2: Grafik Residual (Error per Tahun)
# =============================

st.markdown("<br>", unsafe_allow_html=True)
plot2_col = st.container()

with plot2_col:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("Residual Error per Tahun")

    fig2, ax2 = plt.subplots(figsize=(10, 4))
    bar_colors = ["#00E5FF" if r >= 0 else "#FF4B6E" for r in residuals]

    ax2.bar(years, residuals, color=bar_colors)
    ax2.axhline(0, color="white", linewidth=1.0, linestyle="--")
    ax2.set_xlabel("Tahun")
    ax2.set_ylabel("Residual (GDP aktual - prediksi)")
    ax2.set_title("Distribusi Residual Error Model Euler", fontsize=13)

    st.pyplot(fig2)
    st.caption("Residual positif menunjukkan GDP aktual lebih tinggi daripada prediksi; residual negatif sebaliknya.")
    st.markdown("</div>", unsafe_allow_html=True)


# =============================
# Visualisasi 3: Analisis Skenario (Optimis, Baseline, Pesimis)
# =============================

st.markdown("<br>", unsafe_allow_html=True)
plot3_col = st.container()

with plot3_col:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("Analisis Skenario Laju Pertumbuhan")

    r_baseline = r_value
    r_optimis = r_value * optimis_multiplier
    r_pesimis = r_value * pesimis_multiplier

    t_scenario, g_baseline = euler_simulation(G0, float(years[0]), float(years[-1]), h_value, r_baseline)
    _, g_optimis = euler_simulation(G0, float(years[0]), float(years[-1]), h_value, r_optimis)
    _, g_pesimis = euler_simulation(G0, float(years[0]), float(years[-1]), h_value, r_pesimis)

    fig3, ax3 = plt.subplots(figsize=(10, 5))

    ax3.plot(t_scenario, g_baseline, color="#00E5FF", linewidth=2.0, label="Baseline (r saat ini)")
    ax3.plot(t_scenario, g_optimis, color="#00FF9C", linestyle="--", linewidth=2.0, label="Optimis")
    ax3.plot(t_scenario, g_pesimis, color="#FF4B6E", linestyle=":", linewidth=2.2, label="Pesimis")

    ax3.set_xlabel("Tahun (kontinu)")
    ax3.set_ylabel("GDP (simulasi)")
    ax3.set_title("Simulasi Skenario Pertumbuhan GDP dengan Metode Euler", fontsize=13)
    ax3.legend()

    st.pyplot(fig3)
    st.caption("Tiga skenario laju pertumbuhan memungkinkan analisis sensitivitas terhadap perubahan parameter r.")
    st.markdown("</div>", unsafe_allow_html=True)


# =============================
# Tabel Data dan Residual (Opsional untuk Eksplorasi)
# =============================

st.markdown("<br>", unsafe_allow_html=True)
with st.expander("🧾 Tampilkan Tabel Data dan Residual Secara Rinci"):
    df_view = df_us.copy()
    df_view["Prediksi_Euler"] = baseline_pred
    df_view["Residual"] = residuals
    st.dataframe(df_view, width="stretch")
