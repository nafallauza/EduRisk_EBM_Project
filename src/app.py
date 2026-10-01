import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np


MODEL_PATH = "output/models/ebm_model.pkl"
ENCODER_PATH = "output/models/label_encoder.pkl"
FEATURE_PATH = "output/models/feature_columns.pkl"
DATA_PATH = "data/processed/student_data_processed.csv"

# Kamus terjemahan agar label grafik lebih user-friendly
FEATURE_TRANSLATION = {
    "Age at enrollment": "Usia Saat Masuk",
    "Gender": "Jenis Kelamin",
    "Debtor": "Status Tunggakan",
    "Tuition fees up to date": "Status Pembayaran UKT",
    "Scholarship holder": "Status Penerima Beasiswa",
    "Admission grade": "Nilai Masuk",
    "Curricular units 1st sem (approved)": "Jumlah SKS Lulus Semester 1",
    "Curricular units 2nd sem (approved)": "Jumlah SKS Lulus Semester 2",
    "Curricular units 1st sem (grade)": "IP Semester 1",
    "Curricular units 2nd sem (grade)": "IP Semester 2"
}

st.set_page_config(
    page_title="Dashboard Evaluasi Akademik",
    layout="wide"
)


@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    features = joblib.load(FEATURE_PATH)
    data = pd.read_csv(DATA_PATH)
    return model, encoder, features, data


def base_row(data, features):
    row = {}
    for col in features:
        if col in data.columns:
            row[col] = data[col].median()
        else:
            row[col] = 0
    return row


def convert_ip(ip_value):
    return ip_value * 5


def build_input(data, features, values):
    row = base_row(data, features)

    row["Age at enrollment"] = values["age"]
    row["Gender"] = values["gender"]
    row["Debtor"] = values["debtor"]
    row["Tuition fees up to date"] = values["tuition"]
    row["Scholarship holder"] = values["scholarship"]
    row["Admission grade"] = values["admission_grade"]
    row["Curricular units 1st sem (approved)"] = values["approved_1"]
    row["Curricular units 2nd sem (approved)"] = values["approved_2"]
    row["Curricular units 1st sem (grade)"] = convert_ip(values["ip_1"])
    row["Curricular units 2nd sem (grade)"] = convert_ip(values["ip_2"])

    input_df = pd.DataFrame([row])
    return input_df[features]


# [PENELITIAN KOMENTAR] 
# Plotting Local Explanation. Fungsi ini membaca nilai fitur (nama dan kontribusi bobot) 
# langsung dari model EBM untuk satu individu tertentu. 
# Kontribusi bernilai negatif berarti mendorong probabilitas ke kelas "Keluar",
# sedangkan positif mendorong ke kelas "Lulus".
def plot_local_explanation(names, scores):
    # Menggabungkan dan mengurutkan fitur berdasarkan nilai absolut kontribusinya
    features_scores = list(zip(names, scores))
    features_scores.sort(key=lambda x: abs(x[1]), reverse=True)
    
    # Mengambil 5 fitur teratas
    top_5 = features_scores[:5]
    
    # Dibalik urutannya agar fitur dengan kontribusi terbesar berada di urutan teratas bar chart
    top_5.reverse()
    
    # Menerjemahkan nama fitur ke bahasa Indonesia yang ramah pengguna
    top_names = [FEATURE_TRANSLATION.get(x[0], x[0]) for x in top_5]
    top_scores = [x[1] for x in top_5]
    
    # Memberi warna: Merah muda untuk indikator risiko keluar (skor < 0), Biru muda untuk lulus (skor > 0)
    colors = ['#ff9999' if s < 0 else '#99ccff' for s in top_scores]
    
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(top_names, top_scores, color=colors)
    ax.set_xlabel('Nilai Kontribusi (Log-Odds)')
    ax.set_title('Top 5 Faktor Penentu Prediksi')
    
    # Garis vertikal di 0 sebagai baseline
    ax.axvline(0, color='black', linewidth=1)
    
    # Menambahkan angka (text annotation) di ujung setiap bar chart
    for bar, score in zip(bars, top_scores):
        if score < 0:
            ax.text(score - 0.05, bar.get_y() + bar.get_height()/2, f'{score:.2f}', va='center', ha='right', fontsize=9)
        else:
            ax.text(score + 0.05, bar.get_y() + bar.get_height()/2, f'{score:.2f}', va='center', ha='left', fontsize=9)
            
    # Mengatur batas grafik agar angka tidak terpotong saat disimpan
    max_abs = max([abs(s) for s in top_scores] + [0.1])
    ax.set_xlim(-max_abs*1.5, max_abs*1.5)
    
    st.pyplot(fig)
    return top_5


# [PENELITIAN KOMENTAR]
# Fungsi ini memvisualisasikan Global Explanation EBM. 
# Berbeda dengan local yang spesifik ke satu mahasiswa, plot ini merangkum
# fitur mana yang secara keseluruhan (di seluruh dataset training) paling penting bagi model.
def render_global_analysis(model):
    st.subheader("Analisis Global (Feature Importance)")
    
    st.info(
        "Halaman ini menampilkan penjelasan tingkat makro (Global Explanation). "
        "Tingkat kepentingan diukur menggunakan rata-rata nilai absolut (Mean Absolute Score) "
        "dari semua kontribusi fitur di dalam dataset. Visualisasi ini murni berasal dari arsitektur algoritma EBM."
    )
    
    global_exp = model.explain_global()
    data = global_exp.data()
    names = data['names']
    scores = data['scores']
    
    features_scores = list(zip(names, scores))
    # Mengurutkan fitur berdasarkan importance score
    features_scores.sort(key=lambda x: abs(x[1]), reverse=True)
    
    top_10 = features_scores[:10]
    top_10.reverse()
    
    # Translasi
    top_names = [FEATURE_TRANSLATION.get(x[0], x[0]) for x in top_10]
    top_scores = [x[1] for x in top_10]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_names, top_scores, color='#66b3ff')
    ax.set_xlabel('Tingkat Kepentingan Fitur (Mean Absolute Score)')
    ax.set_title('Top 10 Fitur Paling Berpengaruh (Global Explanation)')
    
    # Anotasi teks
    for bar, score in zip(ax.patches, top_scores):
        ax.text(score + 0.01, bar.get_y() + bar.get_height()/2, f'{score:.3f}', va='center', fontsize=9)
        
    ax.set_xlim(0, max(top_scores)*1.2)
    st.pyplot(fig)


def make_template():
    return pd.DataFrame({
        "age": [19, 20],
        "gender": [1, 0],
        "debtor": [0, 1],
        "tuition_fees_up_to_date": [1, 0],
        "scholarship_holder": [1, 0],
        "admission_grade": [130.0, 115.0],
        "approved_semester_1": [18, 7],
        "approved_semester_2": [20, 6],
        "ip_semester_1": [3.40, 1.80],
        "ip_semester_2": [3.50, 1.70],
    })


def get_manual_values():
    left, right = st.columns(2)

    with left:
        code = st.text_input("Kode Anonim", value="MHS-004", disabled=True)
        age = st.number_input("Usia saat masuk", min_value=15, max_value=60, value=19)
        gender_label = st.selectbox("Jenis Kelamin", ["Perempuan", "Laki-laki"])
        admission_grade = st.number_input("Nilai Masuk", min_value=0.0, max_value=200.0, value=120.0)
        scholarship_label = st.selectbox("Status Penerima Beasiswa", ["Tidak", "Ya"])

    with right:
        tuition_label = st.selectbox("Status Pembayaran UKT", ["Menunggak", "Lunas (Up to date)"])
        debtor_label = st.selectbox("Status Tunggakan Lainnya", ["Tidak", "Ya"])
        approved_1 = st.number_input("Jumlah SKS lulus Semester 1", min_value=0, max_value=30, value=18)
        approved_2 = st.number_input("Jumlah SKS lulus Semester 2", min_value=0, max_value=30, value=18)
        ip_1 = st.number_input("IP Semester 1", min_value=0.0, max_value=4.0, value=3.00, step=0.01)
        ip_2 = st.number_input("IP Semester 2", min_value=0.0, max_value=4.0, value=3.00, step=0.01)

    values = {
        "age": age,
        "gender": 1 if gender_label == "Laki-laki" else 0,
        "admission_grade": admission_grade,
        "scholarship": 1 if scholarship_label == "Ya" else 0,
        "tuition": 1 if tuition_label == "Lunas (Up to date)" else 0,
        "debtor": 1 if debtor_label == "Ya" else 0,
        "approved_1": approved_1,
        "approved_2": approved_2,
        "ip_1": ip_1,
        "ip_2": ip_2,
    }

    return code, values


def render_overview():
    st.subheader("Ringkasan Studi Kasus")

    st.info(
        "Sistem ini digunakan sebagai alat bantu evaluasi akademik untuk mengidentifikasi "
        "mahasiswa yang rentan drop-out berdasarkan prediksi canggih berbasis Explainable Artificial Intelligence (XAI)."
    )

    left, right = st.columns(2)

    with left:
        st.markdown("#### Alur Penggunaan")
        st.write("1. Data mahasiswa dimasukkan secara manual atau massal via CSV.")
        st.write("2. Model AI memprediksi apakah mahasiswa cenderung **Lulus** atau **Keluar**.")
        st.write("3. Sistem membongkar alasan di balik prediksi (Fitur XAI) menjadi kontribusi nilai Log-Odds.")
        st.write("4. Hasil ini membantu dosen pembimbing akademik dalam memberikan pendampingan yang tepat sasaran.")

    with right:
        st.markdown("#### Cara Membaca Grafik XAI")
        st.write("- **Kontribusi Positif (Biru)**: Mendorong dan mendukung hasil prediksi ke arah **Lulus**.")
        st.write("- **Kontribusi Negatif (Merah)**: Mendorong dan meningkatkan risiko ke arah **Keluar**.")
        st.write("- Penjelasan ini diekstrak murni dari model (objektif & transparan), bukan tebakan manual.")

    st.divider()
    st.subheader("Komparasi Model (Visualisasi Evaluasi S1)")
    
    import os
    plot_dir = "output/plots"
    roc_path = f"{plot_dir}/combined_roc_curve.png"
    comp_path = f"{plot_dir}/model_comparison_chart.png"
    
    if os.path.exists(roc_path) and os.path.exists(comp_path):
        col1, col2 = st.columns(2)
        with col1:
            st.image(roc_path, caption="Combined ROC Curve (Perbandingan Diskriminasi Kelas)", use_container_width=True)
            st.info("Kurva ROC menunjukkan perbandingan performa diskriminasi seluruh model. Garis yang paling melengkung ke sudut kiri atas (AUC mendekati 1) menunjukkan performa pemisahan kelas yang paling optimal.")
        with col2:
            st.image(comp_path, caption="Model Performance Comparison", use_container_width=True)
            st.info("Grafik batang komparasi membandingkan Accuracy, Precision, Recall, F1-Score, dan ROC-AUC. Model utama (EBM) diekspektasikan memiliki keseimbangan terbaik tanpa mengorbankan interpretability.")
    else:
        st.warning("Visualisasi komparasi model belum tersedia. Silakan jalankan `train_ebm.py` terlebih dahulu untuk men-generate plot evaluasi.")


def render_individual(model, encoder, features, data):
    st.subheader("Analisis Individual (Local Explanation)")

    st.info(
        "Form ini menganalisis satu mahasiswa secara mendalam. "
        "Visualisasi kontribusi fitur di-generate secara otomatis oleh arsitektur Explainable Boosting Machine."
    )

    code, values = get_manual_values()

    if st.button("Analisis Mahasiswa", type="primary", use_container_width=True):
        input_df = build_input(data, features, values)

        # 1. Prediksi dan Probabilitas
        pred_encoded = model.predict(input_df)
        prediction = encoder.inverse_transform(pred_encoded)[0]
        probabilities = model.predict_proba(input_df)[0]
        
        keluar_idx = list(encoder.classes_).index('Keluar')
        keluar_probability = probabilities[keluar_idx]
        
        probability_df = pd.DataFrame({
            "Kelas": encoder.classes_,
            "Probabilitas (%)": (probabilities * 100).round(2)
        })

        # 2. XAI Lokal
        local_exp = model.explain_local(input_df)
        exp_data = local_exp.data(0)
        
        names = exp_data['names']
        scores = exp_data['scores']

        st.divider()

        left, right = st.columns([1, 1])

        with left:
            st.markdown("### Hasil Prediksi")
            if prediction == "Keluar":
                st.error(f"Prediksi: {prediction} (Risiko Tinggi)")
            else:
                if keluar_probability >= 0.40:
                    st.warning(f"Prediksi: {prediction} (Waspada Risiko Keluar: {keluar_probability*100:.1f}%)")
                else:
                    st.success(f"Prediksi: {prediction} (Aman)")

            st.write("**Kode Anonim:**", code)
            
            st.markdown("#### Detail Probabilitas")
            st.dataframe(
                probability_df,
                use_container_width=True,
                hide_index=True
            )

            # Ekstrak fitur terkuat dan terlemah
            f_scores = list(zip(names, scores))
            f_scores.sort(key=lambda x: x[1])  # Ascending
            
            worst_feature = f_scores[0] # Paling negatif (Keluar)
            best_feature = f_scores[-1] # Paling positif (Lulus)
            
            worst_feature_name = FEATURE_TRANSLATION.get(worst_feature[0], worst_feature[0])
            best_feature_name = FEATURE_TRANSLATION.get(best_feature[0], best_feature[0])
            
            st.markdown("### Interpretasi Model")
            
            st.markdown("#### 1. Penjelasan Sederhana")
            if prediction == "Keluar":
                st.write(f"Berdasarkan profil akademik, model memprediksi mahasiswa ini berisiko **Keluar**. "
                         f"Faktor utama yang paling memicu risiko ini adalah **{worst_feature_name}**. "
                         f"Sebaiknya dosen wali memprioritaskan pemantauan pada aspek tersebut.")
            else:
                st.write(f"Model memprediksi mahasiswa ini mampu **Lulus**. "
                         f"Faktor yang paling kuat mempertahankan performa kelulusannya adalah **{best_feature_name}**. "
                         f"Mahasiswa diharapkan dapat mempertahankan tren positif ini.")
            
            st.markdown("#### 2. Penjelasan Teknis (XAI)")
            if prediction == "Keluar":
                st.write(f"Dari segi algoritma (Log-Odds), fitur `{worst_feature[0]}` "
                         f"memberikan bobot kontribusi negatif terbesar yaitu **{worst_feature[1]:.2f}**, "
                         f"yang secara matematis menekan probabilitas kelas 'Lulus'.")
            else:
                st.write(f"Dari segi algoritma (Log-Odds), fitur `{best_feature[0]}` "
                         f"memberikan bobot kontribusi positif terbesar yaitu **{best_feature[1]:.2f}**, "
                         f"yang secara matematis mendongkrak probabilitas kelas 'Lulus'.")

        with right:
            st.markdown("### Visualisasi Local Explanation")
            # Plot ini diambil murni dari interpretasi model
            plot_local_explanation(names, scores)
            
            st.info(
                "**Cara membaca grafik:**\n"
                "- Balok bernilai positif (biru) berarti meningkatkan peluang prediksi **Lulus**.\n"
                "- Balok bernilai negatif (merah) berarti meningkatkan peluang prediksi **Keluar**."
            )
            st.caption("Visualisasi ini digenerasi murni dari metode Explainable Boosting Machine. Cocok digunakan sebagai screenshot pada pelaporan skripsi.")


def render_batch(model, encoder, features, data):
    st.subheader("Analisis Batch (Skala Besar)")

    st.info(
        "Menganalisis puluhan mahasiswa sekaligus secara efisien menggunakan vektorisasi. "
        "Kolom 'Indikator Risiko' mengekstrak otomatis fitur berisiko tinggi tanpa sistem aturan pakem (rule-based)."
    )

    template = make_template()

    st.download_button(
        label="Download Template CSV",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="template_edurisk.csv",
        mime="text/csv",
        use_container_width=True
    )

    uploaded_file = st.file_uploader("Upload file CSV", type=["csv"])

    if uploaded_file is None:
        return

    uploaded_df = pd.read_csv(uploaded_file)
    required_columns = list(template.columns)
    missing_columns = [col for col in required_columns if col not in uploaded_df.columns]

    if missing_columns:
        st.error("Format CSV belum sesuai.")
        st.write("Kolom yang belum tersedia:", missing_columns)
        return

    # Kumpulkan Data (Persiapan Input ke EBM)
    input_dfs = []
    for index, row_data in uploaded_df.iterrows():
        values = {
            "age": row_data["age"],
            "gender": row_data["gender"],
            "admission_grade": row_data["admission_grade"],
            "scholarship": row_data["scholarship_holder"],
            "tuition": row_data["tuition_fees_up_to_date"],
            "debtor": row_data["debtor"],
            "approved_1": row_data["approved_semester_1"],
            "approved_2": row_data["approved_semester_2"],
            "ip_1": row_data["ip_semester_1"],
            "ip_2": row_data["ip_semester_2"],
        }
        input_dfs.append(build_input(data, features, values).iloc[0])

    batch_df = pd.DataFrame(input_dfs)

    # Prediksi menggunakan Vectorization! Jauh lebih efisien.
    pred_encoded = model.predict(batch_df)
    probabilities = model.predict_proba(batch_df)
    
    # Ambil Explain Local secara bulk/kolektif
    local_exps = model.explain_local(batch_df)
    
    keluar_idx = list(encoder.classes_).index('Keluar')

    results = []
    for i in range(len(batch_df)):
        prediction = encoder.inverse_transform([pred_encoded[i]])[0]
        prob_keluar = probabilities[i][keluar_idx]
        
        # Ekstrak data penjelasan untuk baris ke-i
        exp_data = local_exps.data(i)
        names = exp_data['names']
        scores = exp_data['scores']
        
        f_scores = list(zip(names, scores))
        f_scores.sort(key=lambda x: x[1])
        
        # Tampilkan 3 fitur penyebab utama risiko dengan bahasa yang diterjemahkan
        top_risk_features = [f"{FEATURE_TRANSLATION.get(x[0], x[0])} ({x[1]:.2f})" for x in f_scores[:3] if x[1] < 0]

        results.append({
            "kode_anonim": f"MHS-{i + 1:03d}",
            "prediksi": prediction,
            "probabilitas_keluar": round(prob_keluar * 100, 2),
            "indikator_risiko_xai": " | ".join(top_risk_features) if top_risk_features else "Relatif Aman"
        })

    final_df = pd.DataFrame(results)
    final_df = final_df.sort_values(by="probabilitas_keluar", ascending=False)

    st.success("Analisis CSV berhasil dilakukan.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Data", len(final_df))
    c2.metric("Diprediksi Keluar", (final_df["prediksi"] == "Keluar").sum())
    c3.metric("Rentan Drop-Out (>50%)", (final_df["probabilitas_keluar"] > 50).sum())

    st.markdown("#### Daftar Prioritas Pemantauan")
    st.dataframe(final_df, use_container_width=True, hide_index=True)

    st.download_button(
        label="Download Hasil Analisis",
        data=final_df.to_csv(index=False).encode("utf-8"),
        file_name="hasil_analisis_batch_xai.csv",
        mime="text/csv",
        use_container_width=True
    )


def main():
    model, encoder, features, data = load_assets()

    st.title("Dashboard Evaluasi Risiko Studi Mahasiswa")
    st.caption(
        "Sistem cerdas pendukung keputusan akademik berbasis Explainable Artificial Intelligence (XAI)."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Arsitektur", "Explainable Boosting Machine")
    m2.metric("Evaluasi Utama", "Local & Global Explanation")
    m3.metric("Output", "Lulus & Keluar")
    m4.metric("Fokus", "Tindakan Preventif Akademik")

    st.sidebar.title("Dashboard XAI")
    st.sidebar.caption("Evaluasi Risiko Studi")
    st.sidebar.markdown("---")
    st.sidebar.info("Model dapat dijelaskan secara transparan (Interpretable AI). Keputusan Anda didukung oleh transparansi matematis algoritma.")

    tab_overview, tab_individual, tab_global, tab_batch = st.tabs([
        "Ringkasan",
        "Analisis Individual (Lokal)",
        "Analisis Fitur (Global)",
        "Analisis Batch"
    ])

    with tab_overview:
        render_overview()

    with tab_individual:
        render_individual(model, encoder, features, data)
        
    with tab_global:
        render_global_analysis(model)

    with tab_batch:
        render_batch(model, encoder, features, data)


if __name__ == "__main__":
    main()
