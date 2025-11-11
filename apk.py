import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import time

# ----------------------------------------------------
# KONFIGURASI HALAMAN
# ----------------------------------------------------
st.set_page_config(page_title="Analisis Penjualan", page_icon="🛒", layout="wide")

# ----------------------------------------------------
# HEADER GRADIENT
# ----------------------------------------------------
st.markdown("""
    <div style="background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
                padding: 25px; border-radius: 15px; text-align: center; color: white; margin-bottom: 25px;">
        <h1>📊 Analisis Data Penjualan Toko Mamah Dika</h1>
        <p>Visualisasi & Prediksi Produk Laris / Tidak Laris menggunakan <b>Decision Tree</b> dan <b>Naive Bayes</b></p>
    </div>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# PILIH MODE TEMA
# ----------------------------------------------------
mode = st.sidebar.radio("🎨 Pilih Tema Tampilan", ["🌞 Terang", "🌙 Gelap"])

if mode == "🌞 Terang":
    page_bg = """
    <style>
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(120deg, #e3f2fd 0%, #ffffff 100%);
        color: black;
    }
    [data-testid="stSidebar"] {
        background-color: rgba(255,255,255,0.9);
    }
    </style>
    """
    chart_bg = "white"
    chart_text = "black"
    cmap_tree = "Blues"
    cmap_nb = "Oranges"
else:
    page_bg = """
    <style>
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(120deg, #1f1c2c 0%, #928dab 100%);
        color: #f5f5f5;
    }
    [data-testid="stSidebar"] {
        background-color: rgba(33,33,33,0.9);
        color: #f5f5f5;
    }
    h1, h2, h3, h4, h5, h6, p, div, label {
        color: #f5f5f5 !important;
    }
    </style>
    """
    chart_bg = "#1e1e1e"
    chart_text = "white"
    cmap_tree = "crest"
    cmap_nb = "rocket"

st.markdown(page_bg, unsafe_allow_html=True)

# ----------------------------------------------------
# SIDEBAR UPLOAD FILE
# ----------------------------------------------------
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/1041/1041916.png", width=100)
st.sidebar.header("📂 Upload Data Penjualan")
uploaded_file = st.sidebar.file_uploader("Pilih file CSV", type=["csv"])

# ----------------------------------------------------
# TAB NAVIGASI
# ----------------------------------------------------
tab1, tab2, tab3 = st.tabs(["📋 Data", "🤖 Analisis Model", "🔮 Prediksi Produk Baru"])

# ----------------------------------------------------
# PROSES DATA
# ----------------------------------------------------
if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    # TAB 1 - DATA
    with tab1:
        st.subheader("📊 Data Penjualan")
        st.dataframe(data, use_container_width=True)

        # Statistik Ringkas
        st.markdown("### 📈 Statistik Ringkas")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Produk", len(data))
        if 'Harga' in data.columns:
            col2.metric("Harga Rata-rata", f"Rp {data['Harga'].mean():,.0f}")
        if 'Keterangan' in data.columns:
            persen_laris = (data['Keterangan'].value_counts().get('Laris', 0) / len(data)) * 100
            col3.metric("Persentase Laris", f"{persen_laris:.1f}%")
        else:
            col3.metric("Persentase Laris", "-")

        # Grafik interaktif
        if 'Kategori' in data.columns and 'Keterangan' in data.columns:
            fig = px.histogram(
                data, x="Kategori", color="Keterangan", barmode="group",
                title="Distribusi Produk Berdasarkan Kategori",
                color_discrete_sequence=["#00B4D8", "#F77F00"]
            )
            st.plotly_chart(fig, use_container_width=True)

    # ----------------------------------------------------
    # PREPROCESSING
    # ----------------------------------------------------
    label_encoders = {}
    for col in data.columns:
        if data[col].dtype == 'object':
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col])
            label_encoders[col] = le

    target_col = None
    for col in data.columns:
        if col.lower() in ['label', 'keterangan', 'status']:
            target_col = col
            break

    if target_col is None:
        st.error("❌ Kolom target tidak ditemukan! Gunakan kolom 'Keterangan' atau 'Label'.")
    else:
        X = data.drop(columns=[target_col])
        y = data[target_col]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        # ----------------------------------------------------
        # TAB 2 - ANALISIS MODEL
        # ----------------------------------------------------
        with tab2:
            st.subheader("🧠 Analisis Model")

            with st.spinner("🔄 Sedang memproses model..."):
                time.sleep(1.5)

            col1, col2 = st.columns(2)

            # ---------------- DECISION TREE ----------------
            dt = DecisionTreeClassifier(random_state=42)
            dt.fit(X_train, y_train)
            y_pred_dt = dt.predict(X_test)

            acc_dt = accuracy_score(y_test, y_pred_dt)
            f1_dt = f1_score(y_test, y_pred_dt, average='weighted')

            with col1:
                st.markdown("### 🌳 Pohon Keputusan")
                st.metric("Akurasi", f"{acc_dt:.2%}")
                st.metric("F1-Skor", f"{f1_dt:.2f}")
                fig, ax = plt.subplots(facecolor=chart_bg)
                sns.heatmap(confusion_matrix(y_test, y_pred_dt), annot=True, cmap=cmap_tree, fmt='d')
                plt.title("Confusion Matrix - Decision Tree", color=chart_text)
                plt.xlabel("Prediksi", color=chart_text)
                plt.ylabel("Aktual", color=chart_text)
                plt.tick_params(colors=chart_text)
                st.pyplot(fig)

                with st.expander("🌿 Lihat Struktur Pohon Keputusan"):
                    fig_tree, ax_tree = plt.subplots(figsize=(16, 10), facecolor=chart_bg)
                    plot_tree(
                        dt,
                        filled=True,
                        rounded=True,
                        feature_names=X.columns,
                        class_names=label_encoders[target_col].classes_,
                        fontsize=10,
                        ax=ax_tree
                    )
                    st.pyplot(fig_tree)

            # ---------------- NAIVE BAYES ----------------
            nb = GaussianNB()
            nb.fit(X_train, y_train)
            y_pred_nb = nb.predict(X_test)

            acc_nb = accuracy_score(y_test, y_pred_nb)
            f1_nb = f1_score(y_test, y_pred_nb, average='weighted')

            with col2:
                st.markdown("### 🤖 Bayes Naif")
                st.metric("Akurasi", f"{acc_nb:.2%}")
                st.metric("F1-Skor", f"{f1_nb:.2f}")
                fig2, ax2 = plt.subplots(facecolor=chart_bg)
                sns.heatmap(confusion_matrix(y_test, y_pred_nb), annot=True, cmap=cmap_nb, fmt='d')
                plt.title("Confusion Matrix - Naive Bayes", color=chart_text)
                plt.xlabel("Prediksi", color=chart_text)
                plt.ylabel("Aktual", color=chart_text)
                plt.tick_params(colors=chart_text)
                st.pyplot(fig2)

            # ---------------- PERBANDINGAN ----------------
            st.divider()
            st.markdown("## 📊 Perbandingan Kinerja Model")
            hasil = pd.DataFrame({
                "Algoritma": ["Decision Tree", "Naive Bayes"],
                "Akurasi": [acc_dt, acc_nb],
                "F1-Skor": [f1_dt, f1_nb]
            })

            fig3 = px.bar(hasil, x="Algoritma", y=["Akurasi", "F1-Skor"], barmode="group",
                          title="Perbandingan Akurasi dan F1-Skor",
                          color_discrete_sequence=["#4A90E2", "#F77F00"])
            st.plotly_chart(fig3, use_container_width=True)

            csv = hasil.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Unduh Hasil Analisis (CSV)",
                data=csv,
                file_name="hasil_analisis_penjualan.csv",
                mime="text/csv",
            )

        # ----------------------------------------------------
        # TAB 3 - PREDIKSI PRODUK BARU (versi fix)
        # ----------------------------------------------------
        with tab3:
            st.subheader("🔮 Prediksi Produk Baru")
            with st.form("form_prediksi"):
                nama = st.text_input("Nama Barang")
                kategori = st.text_input("Kategori")
                harga = st.number_input("Harga (Rp)", min_value=0)
                terjual = st.number_input("Jumlah Terjual", min_value=0)
                sisa = st.number_input("Sisa Stok", min_value=0)
                diskon = st.number_input("Diskon (%)", min_value=0)
                submit = st.form_submit_button("Prediksi Sekarang 🚀")

            if submit:
                try:
                    # Pastikan semua kolom sesuai model
                    kolom_model = list(X.columns)
                    input_data = pd.DataFrame([[0]*len(kolom_model)], columns=kolom_model)

                    if "Nama_Barang" in input_data.columns:
                        input_data["Nama_Barang"] = label_encoders.get("Nama_Barang", LabelEncoder()).fit_transform([nama])
                    if "Kategori" in input_data.columns:
                        input_data["Kategori"] = label_encoders["Kategori"].transform([kategori])[0]
                    if "Harga" in input_data.columns:
                        input_data["Harga"] = harga
                    if "Terjual" in input_data.columns:
                        input_data["Terjual"] = terjual
                    if "Sisa" in input_data.columns:
                        input_data["Sisa"] = sisa
                    if "Diskon_(%)" in input_data.columns:
                        input_data["Diskon_(%)"] = diskon

                    pred_dt = dt.predict(input_data)[0]
                    pred_nb = nb.predict(input_data)[0]

                    hasil_dt = label_encoders[target_col].inverse_transform([pred_dt])[0]
                    hasil_nb = label_encoders[target_col].inverse_transform([pred_nb])[0]

                    col1, col2 = st.columns(2)
                    with col1:
                        st.success(f"🌳 **Pohon Keputusan:** {hasil_dt}")
                    with col2:
                        st.info(f"🤖 **Bayes Naif:** {hasil_nb}")

                except Exception as e:
                    st.error(f"⚠️ Terjadi kesalahan saat prediksi: {e}")

else:
    st.info("📁 Silakan unggah file CSV untuk memulai analisis.")
