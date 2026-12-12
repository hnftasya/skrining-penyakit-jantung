import os
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Skrining Risiko Penyakit Jantung",
    page_icon="🫀",
    layout="wide",
)

MODEL_PATH = "best_heart_pipeline.joblib"
COMPARISON_PATH = "model_comparison.csv"


@st.cache_resource
def load_artifact():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


def main():
    st.title("🫀 Sistem Skrining Awal Risiko Penyakit Jantung")
    st.markdown(
        "Aplikasi berbasis **Machine Learning** menggunakan *pipeline* terlatih untuk "
        "memprediksi risiko penyakit kardiovaskular berdasarkan 13 parameter klinis."
    )

    artifact = load_artifact()
    if artifact is None:
        st.error(
            "File `best_heart_pipeline.joblib` belum ditemukan! "
            "Jalankan perintah `python train_model.py` terlebih dahulu di terminal."
        )
        st.stop()

    pipeline = artifact["pipeline"]
    chosen_model_name = artifact["model_name"]

    st.info(f"**Pipeline Aktif Tersimpan:** `{chosen_model_name}` (Dimuat dari `{MODEL_PATH}`)")

    tab1, tab2, tab3 = st.tabs(
        [
            "🩺 Prediksi Pasien",
            "📊 Komparasi 3 Algoritma (CV)",
            "ℹ️ Dokumentasi & Batas Penggunaan",
        ]
    )

    # TAB 1: FORM INPUT KLINIS & PREDIKSI
    with tab1:
        st.subheader("Masukkan Parameter Klinis Pasien")

        with st.form("patient_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                age = st.number_input("Usia (tahun)", min_value=18, max_value=100, value=54)
                sex_label = st.selectbox("Jenis Kelamin", ["Laki-laki (1)", "Perempuan (0)"])
                sex = 1 if "1" in sex_label else 0

                cp_map = {
                    "0 - Typical Angina": 0,
                    "1 - Atypical Angina": 1,
                    "2 - Non-anginal Pain": 2,
                    "3 - Asymptomatic": 3,
                }
                cp = cp_map[st.selectbox("Tipe Nyeri Dada (cp)", list(cp_map.keys()))]
                trestbps = st.number_input("Tekanan Darah Istirahat (mmHg)", min_value=80, max_value=220, value=130)
                chol = st.number_input("Kolesterol Serum (mg/dl)", min_value=100, max_value=600, value=240)

            with col2:
                fbs_label = st.selectbox("Gula Darah Puasa > 120 mg/dl (fbs)", ["Tidak (0)", "Ya (1)"])
                fbs = 1 if "1" in fbs_label else 0

                restecg_map = {
                    "0 - Normal": 0,
                    "1 - Kelainan Gelombang ST-T": 1,
                    "2 - Hipertrofi Ventrikel Kiri": 2,
                }
                restecg = restecg_map[st.selectbox("Hasil EKG Istirahat (restecg)", list(restecg_map.keys()))]
                thalach = st.number_input("Detak Jantung Maksimum (thalach)", min_value=60, max_value=220, value=150)

                exang_label = st.selectbox("Angina Akibat Olahraga (exang)", ["Tidak (0)", "Ya (1)"])
                exang = 1 if "1" in exang_label else 0

            with col3:
                oldpeak = st.number_input("Depresi ST Akibat Olahraga (oldpeak)", min_value=0.0, max_value=7.0, value=1.0, step=0.1)
                slope_map = {
                    "0 - Upsloping (Menanjak)": 0,
                    "1 - Flat (Datar)": 1,
                    "2 - Downsloping (Menurun)": 2,
                }
                slope = slope_map[st.selectbox("Kemiringan Segmen ST (slope)", list(slope_map.keys()))]
                ca = st.selectbox("Jumlah Pembuluh Utama (ca: 0-3)", [0, 1, 2, 3])
                thal_map = {
                    "1 - Normal": 1,
                    "2 - Fixed Defect": 2,
                    "3 - Reversible Defect": 3,
                }
                thal = thal_map[st.selectbox("Status Thalassemia (thal)", list(thal_map.keys()))]

            submitted = st.form_submit_button("🔍 Analisis Risiko Sekarang", use_container_width=True)

        if submitted:
            input_df = pd.DataFrame(
                [
                    {
                        "age": age,
                        "sex": sex,
                        "cp": cp,
                        "trestbps": trestbps,
                        "chol": chol,
                        "fbs": fbs,
                        "restecg": restecg,
                        "thalach": thalach,
                        "exang": exang,
                        "oldpeak": oldpeak,
                        "slope": slope,
                        "ca": ca,
                        "thal": thal,
                    }
                ]
            )

            pred_class = int(pipeline.predict(input_df)[0])
            pred_proba = float(pipeline.predict_proba(input_df)[0][1])

            st.divider()
            res_col1, res_col2 = st.columns([1, 2])
            with res_col1:
                st.metric(
                    label="Probabilitas Risiko Penyakit Jantung",
                    value=f"{pred_proba * 100:.1f}%",
                )
            with res_col2:
                if pred_class == 1:
                    st.error(
                        "⚠️ **HASIL: TERINDIKASI RISIKO TINGGI PENYAKIT JANTUNG**\n\n"
                        "Disarankan segera melakukan pemeriksaan lanjutan dengan dokter spesialis kardiologi."
                    )
                else:
                    st.success(
                        "✅ **HASIL: RISIKO RENDAH (NORMAL)**\n\n"
                        "Parameter berada dalam rentang risiko rendah. Tetap pertahankan pola hidup sehat."
                    )

    # TAB 2: KOMPARASI 3 ALGORITMA
    with tab2:
        st.subheader("Perbandingan Performa 3 Algoritma (5-Fold Cross-Validation)")
        if os.path.exists(COMPARISON_PATH):
            comp_df = pd.read_csv(COMPARISON_PATH)
            st.dataframe(comp_df, use_container_width=True)

            fig, ax = plt.subplots(figsize=(8, 4))
            x = range(len(comp_df))
            width = 0.25
            ax.bar([i - width for i in x], comp_df["Test_Accuracy"], width=width, label="Accuracy", color="#64748B")
            ax.bar(x, comp_df["Test_Recall"], width=width, label="Recall (Sensitivitas)", color="#E11D48")
            ax.bar([i + width for i in x], comp_df["Test_ROC_AUC"], width=width, label="ROC-AUC", color="#0F766E")
            ax.set_xticks(list(x))
            ax.set_xticklabels(comp_df["Algoritma"])
            ax.set_ylim(0, 1.08)
            ax.set_ylabel("Skor Evaluasi")
            ax.set_title("Perbandingan Metrik Utama pada Data Uji")
            ax.legend()
            st.pyplot(fig)
        else:
            st.warning("Data perbandingan model belum tersedia. Jalankan `train_model.py`.")

    # TAB 3: DOKUMENTASI & BATAS PENGGUNAAN
    with tab3:
        st.subheader("Alasan Pemilihan Metrik, Model, dan Batas Penggunaan")
        st.markdown(
            """
            * **Alasan Pemilihan Metrik (Recall & ROC-AUC):** Dalam kasus skrining medis, kesalahan *False Negative* (pasien yang sebenarnya menderita penyakit jantung tetapi diprediksi sehat) dapat menunda penanganan darurat. Oleh karena itu, **Recall** dan **ROC-AUC** menjadi prioritas utama di atas *Accuracy* semata.
            * **Alasan Pemilihan Model:** Model terpilih memberikan keseimbangan terbaik antara sensitivitas deteksi (*Recall*) dan kemampuan diskriminasi probabilitas (*ROC-AUC*) pada validasi silang 5-Fold.
            * **Batas Penggunaan (*Limitations*):**
              1. Model dilatih pada dataset publik Cleveland (303 sampel historis) sehingga belum tentu merepresentasikan karakteristik demografis pasien di Indonesia secara menyeluruh.
              2. Aplikasi ini dirancang sebagai **alat bantu skrining awal dan edukasi**, **bukan pengganti diagnosis medis** oleh dokter spesialis.
            """
        )


if __name__ == "__main__":
    main()