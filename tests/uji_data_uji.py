"""Menguji mode individual dan mode batch dashboard dengan seluruh data uji.

Mode individual: data setiap mahasiswa diisikan satu per satu ke formulir.
Mode batch: seluruh data diunggah sekaligus dalam satu file CSV.
Hasil kedua mode dibandingkan, lalu dihitung performanya terhadap status
sebenarnya.

Keluaran: tests/data_uji.csv (masukan mode batch) dan
output/reports/uji_individual_batch.csv (hasil setiap mahasiswa).
"""
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from html import unescape

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("STREAMLIT_LOGGER_LEVEL", "error")

APP = os.path.abspath("src/app.py")
CSV_PATH = "tests/data_uji.csv"
RESULT_PATH = "output/reports/uji_individual_batch.csv"
WORKERS = 6

# Label isian formulir untuk setiap kolom template CSV
NUMBERS = {
    "enrolled_semester_1": "MK diambil smt 1",
    "approved_semester_1": "MK lulus smt 1",
    "ip_semester_1": "IP smt 1",
    "enrolled_semester_2": "MK diambil smt 2",
    "approved_semester_2": "MK lulus smt 2",
    "ip_semester_2": "IP smt 2",
    "age": "Usia masuk",
    "admission_grade": "Nilai masuk",
}
CHOICES = {
    "tuition_fees_up_to_date": (
        "Biaya kuliah tepat waktu", {1: "Ya", 0: "Tidak"}
    ),
    "debtor": ("Punya tunggakan", {1: "Ya", 0: "Tidak"}),
    "scholarship_holder": ("Penerima beasiswa", {1: "Ya", 0: "Tidak"}),
    "gender": ("Jenis kelamin", {1: "Laki-laki", 0: "Perempuan"}),
}


def load_test_data():
    # Pembagian data sama dengan train_ebm.py
    df = pd.read_csv("data/processed/student_data_processed.csv")
    _, test = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["status_mahasiswa"]
    )
    rows = pd.DataFrame({
        "age": test["Age at enrollment"],
        "gender": test["Gender"],
        "debtor": test["Debtor"],
        "tuition_fees_up_to_date": test["Tuition fees up to date"],
        "scholarship_holder": test["Scholarship holder"],
        "admission_grade": test["Admission grade"],
        "approved_semester_1": test["Curricular units 1st sem (approved)"],
        "approved_semester_2": test["Curricular units 2nd sem (approved)"],
        # Nilai skala 0-20 diubah ke skala IP 0-4 dengan dua desimal seperti
        # pada formulir
        "ip_semester_1": (
            test["Curricular units 1st sem (grade)"] / 5
        ).round(2),
        "ip_semester_2": (
            test["Curricular units 2nd sem (grade)"] / 5
        ).round(2),
        "enrolled_semester_1": test["Curricular units 1st sem (enrolled)"],
        "enrolled_semester_2": test["Curricular units 2nd sem (enrolled)"],
        "course": test["Course"],
    })
    return (
        rows.reset_index(drop=True),
        test["status_mahasiswa"].reset_index(drop=True),
    )


def open_dashboard():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(APP, default_timeout=300).run()


def find(elements, label):
    return next(element for element in elements if element.label == label)


def analyze_individually(rows):
    # Mengisi formulir, menekan tombol, lalu membaca prediksi dan probabilitas
    # yang tampil
    app = open_dashboard()
    results = []
    for _, row in rows.iterrows():
        for column, label in NUMBERS.items():
            box = find(app.number_input, label)
            box.set_value(type(box.value)(row[column]))
        for column, (label, options) in CHOICES.items():
            find(app.selectbox, label).set_value(options[int(row[column])])
        find(app.selectbox, "Program studi").set_value(int(row["course"]))
        find(app.button, "Analisis mahasiswa").click().run()
        page = unescape(" ".join(element.value for element in app.get("html")))
        found = re.search(
            r'class="besar">(Lulus|Keluar) '
            r'<span>\((.+?)\)</span>.*?class="besar">(.+?)%</p>',
            page,
            re.S,
        )
        results.append(found.groups())
    return results


def analyze_batch():
    # Mengunggah satu file CSV berisi seluruh data uji, lalu membaca tabel
    # hasilnya
    app = open_dashboard()
    with open(CSV_PATH, "rb") as f:
        app.file_uploader[0].set_value(
            ("data_uji.csv", f.read(), "text/csv")
        ).run()
    table = app.dataframe[0].value
    # Tabel menyimpan pecahan, yang tampil di layar adalah persen
    table["probabilitas_keluar"] *= 100
    return table.sort_values(
        "kode_anonim",
        key=lambda codes: codes.str.extract(r"(\d+)")[0].astype(int),
    ).reset_index(drop=True)


def same_probability(shown, batch):
    # Mode individual menampilkan satu desimal, mode batch dua desimal
    if shown.startswith(">"):
        return batch >= 99.9
    if shown.startswith("<"):
        return batch <= 0.1
    return abs(float(shown.replace(",", ".")) - batch) <= 0.06


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    rows, status = load_test_data()
    rows, status = rows[:limit], status[:limit]
    rows.to_csv(CSV_PATH, index=False)

    chunks = [rows[i::WORKERS] for i in range(WORKERS)]
    with ProcessPoolExecutor(WORKERS + 1) as pool:
        batch_job = pool.submit(analyze_batch)
        individual = {}
        for chunk, results in zip(
            chunks, pool.map(analyze_individually, chunks)
        ):
            individual.update(zip(chunk.index, results))
        batch = batch_job.result()

    result = pd.DataFrame(
        [individual[i] for i in rows.index],
        columns=[
            "prediksi_individual", "tingkat_risiko", "probabilitas_individual"
        ],
    )
    result.insert(0, "status_sebenarnya", status)
    result["prediksi_batch"] = batch["prediksi"]
    result["probabilitas_batch"] = batch["probabilitas_keluar"]
    result.to_csv(RESULT_PATH, index=False)

    same = [
        same_probability(a, b)
        for a, b in zip(
            result["probabilitas_individual"], result["probabilitas_batch"]
        )
    ]
    print("Mahasiswa diuji:", len(result))
    print(
        "Prediksi sama pada kedua mode:",
        (result["prediksi_individual"] == result["prediksi_batch"]).sum(),
    )
    print("Probabilitas sama pada kedua mode:", sum(same))
    for mode in ("individual", "batch"):
        prediction = result[f"prediksi_{mode}"]
        print(
            mode,
            {
                "accuracy": round(accuracy_score(status, prediction), 4),
                "precision": round(
                    precision_score(status, prediction, pos_label="Keluar"), 4
                ),
                "recall": round(
                    recall_score(status, prediction, pos_label="Keluar"), 4
                ),
                "f1": round(
                    f1_score(status, prediction, pos_label="Keluar"), 4
                ),
            },
        )
    print(
        pd.crosstab(
            result["tingkat_risiko"], result["status_sebenarnya"], margins=True
        ).to_string()
    )


if __name__ == "__main__":
    main()
