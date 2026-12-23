# Dashboard Evaluasi Risiko Studi Mahasiswa Menggunakan Explainable Boosting Machine

## 1. Deskripsi Proyek

Proyek ini merupakan implementasi data mining untuk memprediksi risiko keluar studi mahasiswa berdasarkan data akademik sampai semester 2. Sistem dibangun menggunakan algoritma **Explainable Boosting Machine (EBM)** karena model ini tidak hanya menghasilkan prediksi, tetapi juga mendukung interpretabilitas sehingga hasil prediksi dapat lebih mudah dipahami.

Output sistem tidak digunakan sebagai keputusan akhir terhadap status mahasiswa. Sistem ini berfungsi sebagai alat bantu evaluasi akademik untuk mengidentifikasi mahasiswa yang perlu dipantau berdasarkan performa semester awal.

## 2. Tujuan Proyek

Tujuan dari proyek ini adalah:

1. Membangun model klasifikasi untuk memprediksi status mahasiswa menjadi dua kelas, yaitu **Lulus** dan **Keluar**.
2. Menggunakan algoritma Explainable Boosting Machine untuk memperoleh model yang tetap dapat dijelaskan.
3. Membandingkan EBM dengan Logistic Regression, Decision Tree, dan Random Forest melalui accuracy, precision, recall, F1-score, ROC-AUC, dan confusion matrix.
4. Mengimplementasikan model ke dalam dashboard berbasis Streamlit untuk analisis individual dan batch melalui CSV.

## 3. Dataset

Dataset yang digunakan adalah **Predict Students' Dropout and Academic Success** dari UCI Machine Learning Repository (4.424 mahasiswa, 36 fitur, lisensi CC BY 4.0). Setelah kelas Enrolled dikeluarkan, data yang dipakai berjumlah 3.630 mahasiswa, yaitu 2.209 Lulus dan 1.421 Keluar.

Dataset awal memiliki tiga target kelas:

- Graduate
- Dropout
- Enrolled

Pada proyek ini, data difokuskan menjadi dua kelas:

| Target Asli | Target Baru |
|---|---|
| Graduate | Lulus |
| Dropout | Keluar |
| Enrolled | Tidak digunakan |

Kelas **Enrolled** tidak digunakan karena mahasiswa dengan status tersebut masih aktif dan belum memiliki status akhir.

## 4. Struktur Folder

```text
EduRisk_EBM_Project/
├── data/
│   ├── raw/                     dataset asli
│   └── processed/               dataset dua kelas hasil prepare.py
├── output/
│   ├── models/                  model EBM, model pembanding, encoder, dan daftar fitur
│   ├── reports/                 tabel hasil (cross-validation, data uji, ambang, kurva ROC, uji dashboard)
│   ├── plots/skripsi/           grafik dan foto dashboard untuk BAB IV
│   └── experiments/             kurva ROC setiap model pembanding
├── src/
│   ├── prepare.py               seleksi data dan pemetaan kelas
│   ├── eda.py                   ringkasan dan grafik eksplorasi awal
│   ├── train_ebm.py             cross-validation, pelatihan, dan evaluasi pada data uji
│   ├── evaluate_ebm.py          laporan evaluasi dari model yang tersimpan
│   ├── make_figures.py          grafik dan tabel BAB IV
│   ├── app.py                   dashboard Streamlit
│   └── style.css                tampilan dashboard
├── tests/
│   ├── uji_data_uji.py          pengujian mode individual dan batch dengan 726 data uji
│   ├── data_uji.csv             data uji dalam format template CSV
│   └── blackbox_dashboard.py    pengujian black-box dengan Playwright
├── .streamlit/config.toml       tema dashboard
├── requirements.txt             library untuk dashboard
├── requirements-dev.txt         tambahan untuk pelatihan, grafik, dan pengujian
└── README.md
```

## 5. Tahapan Proyek

### 5.1 Data Preparation

Tahap ini dilakukan pada file:

```bash
src/prepare.py
```

Proses yang dilakukan:

- Membaca dataset mentah dari folder `data/raw`.
- Memilih data dengan status akhir Graduate dan Dropout.
- Mengubah label Graduate menjadi Lulus.
- Mengubah label Dropout menjadi Keluar.
- Menyimpan dataset hasil preprocessing ke folder `data/processed`.

Jalankan perintah berikut:

```bash
python src/prepare.py
```

### 5.2 Training Model

Tahap training dilakukan pada file:

```bash
src/train_ebm.py
```

Model yang digunakan adalah **Explainable Boosting Machine**. Data dibagi menjadi 80% data latih dan 20% data uji secara stratified (`random_state=42`). Jumlah interaksi (5, 10, 15, 20, dan 30) dipilih melalui stratified 5-fold cross-validation pada data latih dengan F1-score kelas Keluar sebagai acuan. Model terpilih dan model pembanding disimpan ke folder `output/models`.

Jalankan perintah berikut:

```bash
python src/train_ebm.py
```

### 5.3 Evaluasi Model

Tahap evaluasi dilakukan pada file:

```bash
src/evaluate_ebm.py
```

Evaluasi menghasilkan:

- Accuracy
- Precision
- Recall
- F1-score
- Classification report
- Confusion matrix
- Feature importance

Jalankan perintah berikut:

```bash
python src/evaluate_ebm.py
python src/make_figures.py
```

### 5.4 Implementasi Dashboard

Dashboard dibuat menggunakan Streamlit pada file:

```bash
src/app.py
```

Dashboard memiliki empat menu, yaitu **Ringkasan**, **Analisis individual**, **Analisis global**, dan **Analisis batch**.

Jalankan dashboard dengan perintah:

```bash
python -m streamlit run src/app.py
```

## 6. Hasil Evaluasi Model

Hasil pada data uji (726 mahasiswa). Precision, recall, dan F1-score dihitung untuk kelas Keluar.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| EBM (30 interaksi) | 0,902 | 0,921 | 0,820 | 0,868 | 0,956 |
| Logistic Regression | 0,915 | 0,937 | 0,838 | 0,885 | 0,951 |
| Random Forest | 0,915 | 0,951 | 0,824 | 0,883 | 0,955 |
| Decision Tree | 0,858 | 0,827 | 0,806 | 0,816 | 0,849 |

Performa EBM setara dengan Logistic Regression dan Random Forest, dengan kelebihan berupa kontribusi setiap fitur yang dapat dibaca langsung dari model.

Dashboard hanya meminta 13 isian. Mode individual dan mode batch diuji dengan 726 data uji yang sama, dan prediksi keduanya sama untuk seluruh mahasiswa.

| Masukan | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Semua 36 fitur | 0,902 | 0,921 | 0,820 | 0,868 |
| Mode individual (13 isian) | 0,902 | 0,961 | 0,782 | 0,862 |
| Mode batch (13 isian) | 0,902 | 0,961 | 0,782 | 0,862 |

## 7. Fitur Dashboard

- **Ringkasan**: alur penggunaan, cara membaca grafik, kurva ROC, dan perbandingan model.
- **Analisis individual**: 13 isian (akademik, administrasi, dan data diri). Hasilnya berupa prediksi, probabilitas keluar, faktor penentu, dan rekomendasi tindak lanjut.
- **Analisis global**: sepuluh fitur terpenting dan arah pengaruh empat fitur utama.
- **Analisis batch**: prediksi banyak mahasiswa melalui file CSV sesuai template, dilengkapi grafik tingkat risiko dan grafik faktor risiko utama.

Pada analisis individual dan batch, 23 fitur lain diisi otomatis dari dataset, yaitu median untuk fitur angka dan modus untuk fitur kategori. Nilai semester diisi dalam skala IP 0–4 lalu dikalikan 5. Kontribusi positif berarti menaikkan risiko Keluar.

## 8. Interpretasi Hasil

Hasil prediksi adalah alat bantu, bukan keputusan akhir. Dashboard menampilkan tiga tingkat risiko, yaitu aman (probabilitas keluar di bawah 40%), waspada (40% sampai 50%), dan risiko tinggi (di atas 50%). Tingkat waspada dan risiko tinggi berarti mahasiswa perlu ditinjau, bukan berarti mahasiswa pasti keluar dari studi.

## 9. Tools dan Library

Library yang digunakan dalam proyek ini:

- Python 3.13 atau lebih baru
- Pandas
- Scikit-learn
- InterpretML
- Streamlit
- Altair (grafik pada dashboard)
- Matplotlib (grafik pada laporan)
- Joblib
- MLflow
- Playwright (hanya untuk pengujian)

## 10. Cara Menjalankan Project

Aktifkan virtual environment, lalu pasang library:

```bash
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux
pip install -r requirements.txt      # cukup untuk menjalankan dashboard
pip install -r requirements-dev.txt  # untuk pelatihan, grafik, dan pengujian
```

Jalankan preprocessing:

```bash
python src/prepare.py
```

Jalankan training:

```bash
python src/train_ebm.py
```

Jalankan evaluasi serta pembuatan grafik dan tabel:

```bash
python src/evaluate_ebm.py
python src/make_figures.py
```

Jalankan dashboard:

```bash
python -m streamlit run src/app.py
```

Jalankan pengujian mode individual dan batch dengan seluruh data uji, lalu perbarui grafiknya:

```bash
python tests/uji_data_uji.py
python src/make_figures.py
```

Jalankan pengujian black-box saat dashboard aktif di `localhost:8501`:

```bash
playwright install chromium
python tests/blackbox_dashboard.py
```

## 11. Kesimpulan

Proyek ini menerapkan Explainable Boosting Machine untuk memprediksi risiko keluar studi mahasiswa pada dua kelas, yaitu Lulus dan Keluar. Model memperoleh accuracy 0,902 dan ROC-AUC 0,956 pada data uji. Fitur yang paling berpengaruh adalah jumlah mata kuliah yang lulus pada semester 2 dan semester 1 serta ketepatan pembayaran biaya kuliah. Model diimplementasikan ke dalam dashboard Streamlit sebagai alat bantu evaluasi akademik.

## 12. Referensi Singkat

1. V. Realinho, M. V. Martins, J. Machado, and L. Baptista, “Predict Students’ Dropout and Academic Success,” UCI Machine Learning Repository.
2. H. Nori, S. Jenkins, P. Koch, and R. Caruana, “InterpretML: A Unified Framework for Machine Learning Interpretability.”
3. C. Rudin, “Stop Explaining Black Box Machine Learning Models for High Stakes Decisions and Use Interpretable Models Instead.”
4. A. Barredo Arrieta et al., “Explainable Artificial Intelligence (XAI): Concepts, taxonomies, opportunities and challenges toward responsible AI.”
