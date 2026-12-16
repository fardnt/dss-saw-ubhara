import streamlit as st
import pandas as pd
import numpy as np

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Starter Kit DSS - Metode SAW & GenAI Explainer",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Sistem Pendukung Keputusan (DSS) Interaktif — Metode SAW")
st.markdown(
    "Template aplikasi **Decision Support System (DSS)** siap pakai untuk Proyek Akhir / Skripsi. "
    "Mendukung simulasi sensitivitas bobot secara real-time, unggah dataset CSV, dan pembuatan ringkasan eksekutif otomatis."
)

# ==============================================================================
# 1. DATA MANAGEMENT SUBSYSTEM (Sidebar: Upload CSV atau Gunakan Data Default)
# ==============================================================================
st.sidebar.header("1️⃣ Sumber Data Alternatif")
data_source = st.sidebar.radio(
    "Pilih sumber data:",
    ["Gunakan Data Contoh (Seleksi Vendor Cloud)", "Upload File CSV Sendiri"]
)

if data_source == "Upload File CSV Sendiri":
    uploaded_file = st.sidebar.file_uploader("Unggah file CSV", type=["csv"])
    st.sidebar.caption(
        "Format CSV: Kolom pertama adalah nama alternatif, kolom berikutnya adalah nilai numerik kriteria."
    )
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        st.warning("Silakan unggah file CSV di sidebar, atau pilih 'Gunakan Data Contoh'.")
        st.stop()
else:
    # Data default: Pemilihan Layanan Cloud Server
    df = pd.DataFrame({
        "Alternatif": ["AWS (Amazon)", "Google Cloud (GCP)", "Microsoft Azure", "Alibaba Cloud", "DigitalOcean"],
        "Biaya_Bulanan_USD": [450, 410, 430, 320, 280],       # Cost
        "Skor_Performa": [95, 92, 90, 82, 78],                # Benefit
        "Skor_Keamanan": [98, 95, 96, 85, 80],                # Benefit
        "Kemudahan_Integrasi": [88, 94, 91, 80, 92]           # Benefit
    })

alt_col = df.columns[0]
criteria_cols = list(df.columns[1:])

# Validasi minimal 2 kriteria numerik
if len(criteria_cols) < 2:
    st.error("Dataset harus memiliki minimal 1 kolom nama alternatif dan 2 kolom kriteria numerik.")
    st.stop()

# ==============================================================================
# 2. MODEL MANAGEMENT SUBSYSTEM (Atur Jenis Kriteria & Slider Bobot Sensitivitas)
# ==============================================================================
st.sidebar.header("2️⃣ Pengaturan Kriteria & Bobot")
st.sidebar.markdown("Geser slider untuk menguji **Analisis Sensitivitas** keputusan:")

criteria_types = {}
raw_weights = {}

for col in criteria_cols:
    with st.sidebar.expander(f"Kriteria: {col}", expanded=True):
        # Tebak otomatis apakah nama kolom mengandung kata biaya/harga/jarak/waktu sebagai Cost
        default_idx = 1 if any(k in col.lower() for k in ["biaya", "harga", "cost", "jarak", "waktu", "risiko"]) else 0
        c_type = st.selectbox(
            f"Sifat ({col})",
            options=["Benefit", "Cost"],
            index=default_idx,
            key=f"type_{col}"
        )
        w_val = st.slider(
            f"Bobot Kepentingan ({col})",
            min_value=0,
            max_value=100,
            value=25,
            step=5,
            key=f"weight_{col}"
        )
        criteria_types[col] = c_type
        raw_weights[col] = w_val

# Normalisasi bobot agar total selalu 100% (1.0) meski user menggeser slider bebas
total_raw_weight = sum(raw_weights.values())
if total_raw_weight == 0:
    st.error("Total bobot tidak boleh 0. Naikkan minimal satu slider bobot di sidebar.")
    st.stop()

norm_weights = {col: raw_weights[col] / total_raw_weight for col in criteria_cols}

# ==============================================================================
# MESIN PERHITUNGAN SAW (SIMPLE ADDITIVE WEIGHTING)
# ==============================================================================
def calculate_saw(dataframe, alt_column, crit_columns, crit_types, weights_dict):
    norm_df = dataframe[[alt_column]].copy()
    
    for col in crit_columns:
        col_values = dataframe[col].astype(float)
        if crit_types[col] == "Benefit":
            max_val = col_values.max()
            norm_df[col] = col_values / max_val if max_val != 0 else 0
        else:  # Cost
            min_val = col_values.min()
            norm_df[col] = min_val / col_values.replace(0, np.nan)
            norm_df[col] = norm_df[col].fillna(0)
            
    # Hitung Skor Preferensi Akhir (V)
    scores = np.zeros(len(dataframe))
    for col in crit_columns:
        scores += norm_df[col] * weights_dict[col]
        
    result_df = dataframe[[alt_column]].copy()
    result_df["Skor_Akhir_SAW"] = np.round(scores, 4)
    result_df["Ranking"] = result_df["Skor_Akhir_SAW"].rank(ascending=False, method="min").astype(int)
    result_df = result_df.sort_values(by="Ranking", ascending=True).reset_index(drop=True)
    
    return norm_df, result_df

norm_matrix, ranking_df = calculate_saw(df, alt_col, criteria_cols, criteria_types, norm_weights)

# ==============================================================================
# 3. USER INTERFACE SUBSYSTEM (Dashboard Utama)
# ==============================================================================
# Ringkasan Bobot Terkini
st.subheader("⚖️ Distribusi Bobot Kriteria Aktif (Ternormalisasi)")
weight_summary_df = pd.DataFrame({
    "Kriteria": criteria_cols,
    "Sifat": [criteria_types[c] for c in criteria_cols],
    "Bobot (%)": [f"{norm_weights[c]*100:.1f}%" for c in criteria_cols]
})
st.dataframe(weight_summary_df.T, use_container_width=True)

col_left, col_right = st.columns([1.1, 1])

with col_left:
    st.subheader("📋 Matriks Keputusan Awal (Data Mentah)")
    st.dataframe(df, use_container_width=True)
    
    with st.expander("🔍 Lihat Matriks Ternormalisasi (R)"):
        st.dataframe(norm_matrix.style.format({c: "{:.3f}" for c in criteria_cols}), use_container_width=True)

with col_right:
    st.subheader("🏆 Hasil Perankingan Akhir (Metode SAW)")
    st.dataframe(
        ranking_df.style.highlight_max(subset=["Skor_Akhir_SAW"], color="#C6F6D5"),
        use_container_width=True
    )
    
    # Visualisasi Grafik Batang
    chart_data = ranking_df.set_index(alt_col)["Skor_Akhir_SAW"]
    st.bar_chart(chart_data)

# ==============================================================================
# 4. INTEGRASI GENERATIVE AI (AUGMENTED DECISION EXPLAINER)
# ==============================================================================
st.divider()
st.subheader("🤖 Modul Penjelasan Eksekutif (Generative AI Decision Explainer)")

winner_name = ranking_df.loc[0, alt_col]
winner_score = ranking_df.loc[0, "Skor_Akhir_SAW"]
runner_up_name = ranking_df.loc[1, alt_col]
runner_up_score = ranking_df.loc[1, "Skor_Akhir_SAW"]
top_criterion = max(norm_weights, key=norm_weights.get)

# Ringkasan Deterministik Otomatis (Selalu jalan tanpa API Key)
st.success(
    f"**Rekomendasi Sistem:** Berdasarkan konfigurasi bobot saat ini, **{winner_name}** menempati **Peringkat 1** "
    f"dengan skor preferensi **{winner_score:.4f}**, unggul selisih **{(winner_score - runner_up_score):.4f}** poin "
    f"dari **{runner_up_name}** di peringkat kedua. Keputusan ini paling dipengaruhi oleh kriteria **{top_criterion}** "
    f"(bobot **{norm_weights[top_criterion]*100:.1f}%**)."
)

# Fitur Tambahan untuk Mahasiswa: Generator Prompt & Simulasi API LLM
with st.expander("✨ Ekspor Prompt ke LLM / Integrasi Gemini API (Untuk Proyek Mahasiswa)"):
    st.markdown(
        "Mahasiswa dapat menghubungkan bagian ini ke **Google Gemini API (`google-genai`)** atau menyalin "
        "prompt terstruktur di bawah ini untuk menghasilkan analisis risiko otomatis:"
    )
    generated_prompt = f"""Bertindaklah sebagai Konsultan Senior Sistem Pendukung Keputusan.
Berikut adalah hasil perankingan menggunakan metode SAW:
{ranking_df.to_string(index=False)}

Bobot kriteria yang digunakan:
{weight_summary_df.to_string(index=False)}

Tugas Anda:
1. Buat ringkasan eksekutif 1 paragraf untuk manajemen mengapa '{winner_name}' terpilih.
2. Jelaskan trade-off atau kelemahan utama dari '{winner_name}' dibandingkan '{runner_up_name}'.
3. Berikan 2 langkah mitigasi risiko sebelum keputusan ini dieksekusi."""
    
    st.code(generated_prompt, language="text")
