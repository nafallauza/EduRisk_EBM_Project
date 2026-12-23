import os
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = "output/models/ebm_model.pkl"
ENCODER_PATH = "output/models/label_encoder.pkl"
FEATURE_PATH = "output/models/feature_columns.pkl"
DATA_PATH = "data/processed/student_data_processed.csv"
COMPARISON_PATH = "output/reports/model_comparison.csv"
ROC_PATH = "output/reports/kurva_roc.csv"

# Batas probabilitas keluar untuk tingkat waspada
WARNING_LIMIT = 0.40

# Warna grafik, dipakai juga oleh src/make_figures.py agar sama dengan gambar
# di BAB IV
RISK_COLOR = "#D03B3B"
SAFE_COLOR = "#2A78D6"
MODEL_COLORS = {
    "EBM": "#8A2A8C",
    "Logistic Regression": "#EB6834",
    "Random Forest": "#1BAF7A",
    "Decision Tree": "#EDA100",
}
LEVEL_COLORS = {
    "Risiko tinggi": RISK_COLOR, "Waspada": "#EDA100", "Aman": "#2E9E5B"
}

# Kamus terjemahan agar label grafik lebih user-friendly.
# Dataset memakai jumlah mata kuliah (curricular units), bukan SKS.
FEATURE_TRANSLATION = {
    "Marital Status": "Status perkawinan",
    "Application mode": "Jalur pendaftaran",
    "Application order": "Urutan pilihan",
    "Course": "Program studi",
    "Daytime/evening attendance": "Kelas pagi/malam",
    "Previous qualification": "Pendidikan sebelumnya",
    "Previous qualification (grade)": "Nilai pendidikan sebelumnya",
    "Nacionality": "Kewarganegaraan",
    "Mother's qualification": "Pendidikan ibu",
    "Father's qualification": "Pendidikan ayah",
    "Mother's occupation": "Pekerjaan ibu",
    "Father's occupation": "Pekerjaan ayah",
    "Admission grade": "Nilai masuk",
    "Displaced": "Merantau",
    "Educational special needs": "Kebutuhan khusus",
    "Debtor": "Punya tunggakan",
    "Tuition fees up to date": "Biaya kuliah tepat waktu",
    "Gender": "Jenis kelamin",
    "Scholarship holder": "Penerima beasiswa",
    "Age at enrollment": "Usia saat masuk",
    "International": "Mahasiswa internasional",
    "Curricular units 1st sem (credited)": "MK diakui smt 1",
    "Curricular units 1st sem (enrolled)": "MK diambil smt 1",
    "Curricular units 1st sem (evaluations)": "MK dievaluasi smt 1",
    "Curricular units 1st sem (approved)": "MK lulus smt 1",
    "Curricular units 1st sem (grade)": "Nilai rata-rata smt 1",
    "Curricular units 1st sem (without evaluations)": (
        "MK tanpa evaluasi smt 1"
    ),
    "Curricular units 2nd sem (credited)": "MK diakui smt 2",
    "Curricular units 2nd sem (enrolled)": "MK diambil smt 2",
    "Curricular units 2nd sem (evaluations)": "MK dievaluasi smt 2",
    "Curricular units 2nd sem (approved)": "MK lulus smt 2",
    "Curricular units 2nd sem (grade)": "Nilai rata-rata smt 2",
    "Curricular units 2nd sem (without evaluations)": (
        "MK tanpa evaluasi smt 2"
    ),
    "Unemployment rate": "Tingkat pengangguran",
    "Inflation rate": "Tingkat inflasi",
    "GDP": "PDB",
}

# Kode program studi sesuai dokumentasi dataset UCI
COURSE_NAMES = {
    33: "Teknologi Produksi Biofuel",
    171: "Desain Animasi dan Multimedia",
    8014: "Layanan Sosial (kelas malam)",
    9003: "Agronomi",
    9070: "Desain Komunikasi",
    9085: "Keperawatan Hewan",
    9119: "Teknik Informatika",
    9130: "Ekuikultur",
    9147: "Manajemen",
    9238: "Layanan Sosial",
    9254: "Pariwisata",
    9500: "Keperawatan",
    9556: "Kebersihan Gigi",
    9670: "Manajemen Periklanan dan Pemasaran",
    9773: "Jurnalisme dan Komunikasi",
    9853: "Pendidikan Dasar",
    9991: "Manajemen (kelas malam)",
}

# Fitur berupa kode kategori. Nilai bawaannya modus, karena median dari kode
# tidak bermakna.
CATEGORY_COLUMNS = {
    "Marital Status",
    "Application mode",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Displaced",
    "Educational special needs",
    "International",
}

st.set_page_config(
    page_title="Dashboard Evaluasi Risiko Studi Mahasiswa",
    page_icon=":material/school:",
    layout="wide"
)


def translate(name):
    # Fitur interaksi EBM bernama "A & B", terjemahkan tiap bagiannya
    return " × ".join(
        FEATURE_TRANSLATION.get(part, part) for part in name.split(" & ")
    )


def comma(value, digits=2):
    # Format angka Indonesia: koma desimal dan tanda minus
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def signed(value):
    return f"+{comma(value)}" if value > 0 else comma(value)


def thousands(value):
    return f"{value:,}".replace(",", ".")


def percent(probability):
    # Pembulatan tidak boleh membuat prediksi terlihat pasti 0% atau 100%
    if probability > 0.999:
        return "&gt; 99,9%"
    if probability < 0.001:
        return "&lt; 0,1%"
    return f"{comma(probability * 100, 1)}%"


def risk_scores(scores):
    # Skor EBM mengarah ke kelas Lulus, sehingga dibalik: positif berarti
    # menaikkan risiko Keluar
    return [-float(score) for score in scores]


def recommend(feature):
    # Interaksi "A & B" diwakili fitur pertamanya
    feature = feature.split(" & ")[0]
    if "(enrolled)" in feature:
        return (
            "Tinjau beban dan rencana studi semester berikutnya bersama dosen "
            "wali."
        )
    if "Curricular units" in feature:
        return (
            "Jadwalkan bimbingan akademik untuk meninjau mata kuliah yang "
            "belum lulus."
        )
    if feature in ("Tuition fees up to date", "Debtor"):
        return (
            "Koordinasikan dengan bagian keuangan terkait kendala pembayaran "
            "dan opsi keringanan."
        )
    if feature == "Scholarship holder":
        return "Informasikan peluang beasiswa atau bantuan biaya pendidikan."
    if feature in ("Admission grade", "Previous qualification (grade)"):
        return (
            "Tawarkan pendampingan belajar (tutor sebaya) untuk penguatan "
            "materi dasar."
        )
    if feature == "Course":
        return (
            "Koordinasikan dengan program studi terkait pola risiko di prodi "
            "ini."
        )
    return "Lakukan pemantauan berkala bersama dosen wali."


def recommendations(names, scores, limit=3):
    # Rekomendasi dari faktor yang paling menaikkan risiko, tanpa duplikat
    raising = sorted(
        ((s, n) for n, s in zip(names, scores) if s > 0), reverse=True
    )
    return list(dict.fromkeys(recommend(n) for _, n in raising[:limit]))


@st.cache_resource(show_spinner="Memuat model dan data...")
def load_assets():
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    features = joblib.load(FEATURE_PATH)
    data = pd.read_csv(DATA_PATH)
    return model, encoder, features, data


def base_row(data, features):
    # Nilai bawaan untuk fitur yang tidak diisi: modus untuk kategori, median
    # untuk angka
    return {
        col: data[col].mode()[0]
        if col in CATEGORY_COLUMNS
        else data[col].median()
        for col in features
    }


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

    # Kolom opsional: CSV batch lama tidak memilikinya, sehingga memakai nilai
    # bawaan
    optional = {
        "course": "Course",
        "enrolled_1": "Curricular units 1st sem (enrolled)",
        "enrolled_2": "Curricular units 2nd sem (enrolled)",
    }
    for key, col in optional.items():
        if key in values:
            row[col] = values[key]

    # Jaga agar MK diambil tidak lebih kecil dari MK lulus
    for sem in ("1st", "2nd"):
        enrolled = f"Curricular units {sem} sem (enrolled)"
        row[enrolled] = max(
            row[enrolled], row[f"Curricular units {sem} sem (approved)"]
        )

    input_df = pd.DataFrame([row])
    return input_df[features]


def card(name, height="content"):
    # Kotak putih berbingkai, warnanya diatur di src/style.css
    return st.container(border=True, key=f"kartu_{name}", height=height)


def comma_axis(title, **options):
    # Sumbu grafik dengan koma desimal dan titik ribuan
    swap = (
        "replace(replace(replace(datum.label, ',', ';'), '.', ','), ';', '.')"
    )
    return alt.Axis(title=title, labelExpr=swap, **options)


def show_chart(chart, height, description):
    chart = chart.properties(
        height=height, padding={"left": 0, "top": 5, "right": 5, "bottom": 0}
    )
    chart = chart.configure_axis(
        labelFontSize=13, titleFontSize=13, titleFontWeight="normal"
    )
    chart = chart.configure_legend(labelFontSize=13, symbolStrokeWidth=3)
    st.altair_chart(chart, width="stretch", alt=description)


# Penjelasan lokal: kontribusi setiap fitur untuk satu mahasiswa, dibaca
# langsung dari model EBM.
# Kontribusi positif menaikkan risiko Keluar, kontribusi negatif menurunkannya.
def plot_local_explanation(names, scores):
    # Lima fitur dengan nilai mutlak kontribusi terbesar
    top = sorted(
        zip(names, scores), key=lambda item: abs(item[1]), reverse=True
    )[:5]
    table = pd.DataFrame({
        "Faktor": [translate(name) for name, _ in top],
        "Kontribusi": [score for _, score in top],
        "Nilai": [signed(score) for _, score in top],
        "Arah": [
            "Menaikkan risiko" if score > 0 else "Menurunkan risiko"
            for _, score in top
        ],
    })

    # Sumbu dilebihkan agar angka di ujung batang tidak terpotong
    low, high = (
        min(0, table["Kontribusi"].min()),
        max(0, table["Kontribusi"].max()),
    )
    space = (high - low) * 0.2
    limits = [low - space if low < 0 else 0, high + space if high > 0 else 0]
    base = alt.Chart(table).encode(
        x=alt.X(
            "Kontribusi:Q",
            scale=alt.Scale(domain=limits, nice=False),
            axis=comma_axis(
                "Kontribusi ke risiko Keluar (log-odds)", tickCount=5
            ),
        ),
        y=alt.Y(
            "Faktor:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)
        ),
        tooltip=["Faktor", "Nilai", "Arah"],
    )
    bars = base.mark_bar(size=20, cornerRadiusEnd=4).encode(
        color=alt.Color(
            "Arah:N",
            legend=alt.Legend(title=None, orient="top"),
            scale=alt.Scale(
                domain=["Menaikkan risiko", "Menurunkan risiko"],
                range=[RISK_COLOR, SAFE_COLOR],
            ),
        )
    )
    raising = base.transform_filter("datum.Kontribusi > 0").mark_text(
        align="left", dx=5, fontSize=13
    ).encode(text="Nilai")
    lowering = base.transform_filter("datum.Kontribusi <= 0").mark_text(
        align="right", dx=-5, fontSize=13
    ).encode(text="Nilai")
    zero = alt.Chart(pd.DataFrame({"nol": [0]})).mark_rule(
        color="#655C68"
    ).encode(x="nol:Q")
    show_chart(
        bars + zero + raising + lowering,
        300,
        "Lima faktor dengan kontribusi terbesar",
    )


def plot_bars(names, values, colors, title, description, digits=0):
    # Grafik batang mendatar dengan angka di ujung setiap batang
    table = pd.DataFrame({
        "Nama": names,
        "Jumlah": values,
        "Angka": [comma(value, digits) for value in values],
    })
    base = alt.Chart(table).encode(
        x=alt.X(
            "Jumlah:Q",
            axis=comma_axis(
                title, tickCount=5, tickMinStep=1 if digits == 0 else 0.1
            ),
            scale=alt.Scale(
                domain=[0, max(table["Jumlah"].max(), 1) * 1.15], nice=False
            ),
        ),
        y=alt.Y(
            "Nama:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)
        ),
        tooltip=[
            alt.Tooltip("Nama:N", title="Nama"),
            alt.Tooltip("Angka:N", title=title),
        ],
    )
    bars = base.mark_bar(size=20, cornerRadiusEnd=4).encode(
        color=alt.Color(
            "Nama:N",
            legend=None,
            scale=alt.Scale(domain=list(names), range=colors),
        )
    )
    numbers = base.mark_text(
        align="left", dx=5, fontSize=13
    ).encode(text="Angka")
    show_chart(bars + numbers, 60 + 28 * len(table), description)


def plot_shape(name, shape):
    # Arah pengaruh setiap nilai fitur. Skor dibalik, sehingga batas atas dan
    # bawahnya ikut bertukar.
    scores = risk_scores(shape["scores"])
    lower, upper = (
        risk_scores(shape["upper_bounds"]),
        risk_scores(shape["lower_bounds"]),
    )
    edges = list(shape["names"])
    zero = alt.Chart(pd.DataFrame({"nol": [0]})).mark_rule(
        color="#655C68"
    ).encode(y="nol:Q")
    axis = comma_axis("Risiko Keluar (log-odds)", tickCount=5)

    if len(edges) == 3:  # fitur biner: 0 = Tidak, 1 = Ya
        table = pd.DataFrame({
            "Isi": ["Tidak", "Ya"],
            "Skor": scores,
            "Nilai": [signed(s) for s in scores],
        })
        chart = alt.Chart(table).mark_bar(size=24, cornerRadiusEnd=4).encode(
            x=alt.X("Isi:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Skor:Q", axis=axis),
            color=alt.condition(
                "datum.Skor > 0", alt.value(RISK_COLOR), alt.value(SAFE_COLOR)
            ),
            tooltip=["Isi", "Nilai"],
        )
    else:
        # Titik terakhir diulang agar anak tangga paling kanan ikut tergambar
        table = pd.DataFrame({
            "Isi": edges,
            "Skor": scores + scores[-1:],
            "Bawah": lower + lower[-1:],
            "Atas": upper + upper[-1:],
        })
        base = alt.Chart(table).encode(
            x=alt.X(
                "Isi:Q", title=None, axis=alt.Axis(tickCount=8, format="d")
            )
        )
        band = base.mark_area(
            interpolate="step-after", color=MODEL_COLORS["EBM"], opacity=0.15
        ).encode(y=alt.Y("Bawah:Q", axis=axis), y2="Atas:Q")
        line = base.mark_line(
            interpolate="step-after", color=MODEL_COLORS["EBM"], strokeWidth=2
        ).encode(
            y="Skor:Q",
            tooltip=[
                alt.Tooltip("Isi:Q", title="Nilai fitur", format=".0f"),
                alt.Tooltip("Skor:Q", format="+.2f"),
            ],
        )
        chart = band + line

    st.markdown(f"**{translate(name)}**")
    show_chart(chart + zero, 190, f"Arah pengaruh {translate(name)}")


def plot_roc(table):
    # Kurva ROC setiap model pada data uji, dengan Keluar sebagai kelas positif
    lines = alt.Chart(table).mark_line(strokeWidth=2).encode(
        x=alt.X("fpr:Q", axis=comma_axis("False Positive Rate", tickCount=5)),
        y=alt.Y("tpr:Q", axis=comma_axis("True Positive Rate", tickCount=5)),
        order="urutan:Q",
        color=alt.Color(
            "model:N",
            legend=alt.Legend(title=None, orient="bottom-right"),
            scale=alt.Scale(
                domain=list(MODEL_COLORS), range=list(MODEL_COLORS.values())
            ),
        ),
        tooltip=[
            alt.Tooltip("model:N", title="Model"),
            alt.Tooltip("fpr:Q", title="FPR", format=".2f"),
            alt.Tooltip("tpr:Q", title="TPR", format=".2f"),
        ],
    )
    diagonal = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
        color="#B9B2BB", strokeDash=[6, 4]
    ).encode(x="x", y="y")
    show_chart(diagonal + lines, 320, "Kurva ROC empat model pada data uji")


def show_numbers(cells):
    items = "".join(
        f'<div><p>{label}</p><p class="besar">{value}</p>'
        f'<p class="catatan">{note}</p></div>'
        for label, value, note in cells
    )
    st.html(f'<div class="angka">{items}</div>')


def risk_level(prediction, probability):
    # Waspada: masih diprediksi Lulus, tetapi probabilitas keluarnya sudah
    # mencapai 40%
    if prediction == "Keluar":
        return "Risiko tinggi"
    return "Waspada" if probability >= WARNING_LIMIT else "Aman"


def show_result(prediction, probability):
    level = risk_level(prediction, probability).lower()
    st.html(f"""
    <section class="hasil {level}">
      <div>
        <p class="judul">Hasil prediksi</p>
        <p class="besar">{prediction} <span>({level})</span></p>
        <p>Batas waspada 40% dan batas prediksi Keluar 50%.</p>
      </div>
      <div>
        <p class="judul">Probabilitas keluar</p>
        <p class="besar">{percent(probability)}</p>
        <div class="skala">
          <span></span><span></span><span></span>
          <i style="left: {probability * 100:.1f}%"></i>
        </div>
        <p class="batas">
          <span>0%</span><span>40%</span><span>50%</span><span>100%</span>
        </p>
      </div>
    </section>
    <script>
      // Hasil muncul di bawah formulir, sehingga halaman digeser ke sana
      document.querySelector(".hasil").scrollIntoView({{behavior: "smooth"}});
    </script>
    """, unsafe_allow_javascript=True)


def make_template():
    return pd.DataFrame({
        "age": [19, 20],
        "gender": [1, 0],
        "debtor": [0, 1],
        "tuition_fees_up_to_date": [1, 0],
        "scholarship_holder": [1, 0],
        "admission_grade": [130.0, 115.0],
        "approved_semester_1": [6, 2],
        "approved_semester_2": [6, 1],
        "ip_semester_1": [3.40, 1.80],
        "ip_semester_2": [3.50, 1.70],
        "enrolled_semester_1": [6, 6],
        "enrolled_semester_2": [6, 6],
        "course": [9119, 9147],
    })


# Kolom template yang boleh tidak ada di CSV (format lama), beserta kunci
# input-nya
OPTIONAL_CSV_COLUMNS = {
    "enrolled_semester_1": "enrolled_1",
    "enrolled_semester_2": "enrolled_2",
    "course": "course",
}


def get_manual_values():
    mk_help = (
        "Jumlah mata kuliah (bukan SKS). Rata-rata di dataset: diambil 6, "
        "lulus 5."
    )
    ip_help = "Skala 0–4, dikonversi ke skala 0–20 sesuai dataset."

    with card("akademik"):
        st.markdown("##### :material/menu_book: Akademik")
        c1, c2, c3 = st.columns(3)
        enrolled_1 = c1.number_input(
            "MK diambil smt 1",
            min_value=0,
            max_value=26,
            value=6,
            help=mk_help,
        )
        approved_1 = c2.number_input(
            "MK lulus smt 1", min_value=0, max_value=26, value=6, help=mk_help
        )
        ip_1 = c3.number_input(
            "IP smt 1",
            min_value=0.0,
            max_value=4.0,
            value=3.00,
            step=0.01,
            help=ip_help,
        )
        c1, c2, c3 = st.columns(3)
        enrolled_2 = c1.number_input(
            "MK diambil smt 2",
            min_value=0,
            max_value=23,
            value=6,
            help=mk_help,
        )
        approved_2 = c2.number_input(
            "MK lulus smt 2", min_value=0, max_value=20, value=6, help=mk_help
        )
        ip_2 = c3.number_input(
            "IP smt 2",
            min_value=0.0,
            max_value=4.0,
            value=3.00,
            step=0.01,
            help=ip_help,
        )

    with card("administrasi"):
        st.markdown("##### :material/payments: Administrasi")
        c1, c2, c3 = st.columns(3)
        tuition_label = c1.selectbox(
            "Biaya kuliah tepat waktu", ["Ya", "Tidak"]
        )
        debtor_label = c2.selectbox("Punya tunggakan", ["Tidak", "Ya"])
        scholarship_label = c3.selectbox("Penerima beasiswa", ["Tidak", "Ya"])

    with card("data_diri"):
        st.markdown("##### :material/person: Data diri")
        c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
        course = c1.selectbox(
            "Program studi", list(COURSE_NAMES),
            index=list(COURSE_NAMES).index(9119), format_func=COURSE_NAMES.get
        )
        age = c2.number_input(
            "Usia masuk", min_value=15, max_value=70, value=19
        )
        gender_label = c3.selectbox(
            "Jenis kelamin", ["Perempuan", "Laki-laki"]
        )
        admission_grade = c4.number_input(
            "Nilai masuk",
            min_value=0.0,
            max_value=200.0,
            value=125.0,
            help="Skala 0–200 sesuai dataset.",
        )

    values = {
        "course": course,
        "enrolled_1": enrolled_1,
        "enrolled_2": enrolled_2,
        "age": age,
        "gender": 1 if gender_label == "Laki-laki" else 0,
        "admission_grade": admission_grade,
        "scholarship": 1 if scholarship_label == "Ya" else 0,
        "tuition": 1 if tuition_label == "Ya" else 0,
        "debtor": 1 if debtor_label == "Ya" else 0,
        "approved_1": approved_1,
        "approved_2": approved_2,
        "ip_1": ip_1,
        "ip_2": ip_2,
    }

    return values


def render_overview(data, features):
    metrics = (
        pd.read_csv(COMPARISON_PATH)
        if os.path.exists(COMPARISON_PATH)
        else pd.DataFrame()
    )

    if not metrics.empty:
        status = data["status_mahasiswa"].value_counts()
        ebm = metrics[metrics["Model"].str.startswith("EBM")].iloc[0]
        cells = [
            (
                "Data mahasiswa",
                thousands(len(data)),
                f"{thousands(status['Lulus'])} Lulus, "
                f"{thousands(status['Keluar'])} Keluar",
            ),
            ("Fitur model", len(features), "13 diisi pengguna"),
            ("Accuracy EBM", comma(ebm["Accuracy"], 3), "pada data uji"),
            ("ROC-AUC EBM", comma(ebm["ROC-AUC"], 3), "pada data uji"),
        ]
        show_numbers(cells)

    with card("alur"):
        st.markdown("#### Alur penggunaan")
        st.html("""
        <ol class="langkah">
          <li><b>1</b>Data mahasiswa diisi lewat formulir atau file CSV.</li>
          <li><b>2</b>Model memprediksi kelas Lulus atau Keluar.</li>
          <li><b>3</b>Grafik menampilkan faktor yang memengaruhi prediksi.</li>
          <li><b>4</b>Hasil membantu dosen wali menentukan pendampingan.</li>
        </ol>
        """)

    with card("warna"):
        st.markdown("#### Cara membaca grafik")
        st.html(f"""
        <p class="warna">
          <span><i style="background: {RISK_COLOR}"></i>Merah (positif)
            menaikkan risiko Keluar</span>
          <span><i style="background: {SAFE_COLOR}"></i>Biru (negatif)
            menurunkan risiko Keluar</span>
        </p>
        """)

    with card("perbandingan"):
        st.markdown("#### Perbandingan model")
        if metrics.empty or not os.path.exists(ROC_PATH):
            st.warning(
                "Hasil perbandingan belum tersedia. Jalankan `train_ebm.py` "
                "lalu `make_figures.py` terlebih dahulu."
            )
            return
        left, right = st.columns([2, 3])
        with left:
            plot_roc(pd.read_csv(ROC_PATH))
            st.caption(
                "Semakin dekat kurva ROC ke sudut kiri atas, semakin baik "
                "model memisahkan kelas Lulus dan Keluar."
            )
        with right:
            table = metrics.set_index("Model").map(
                lambda value: comma(value, 3)
            ).reset_index()
            table["Model"] = table["Model"].replace(
                r"EBM \(ebm_interaction_(\d+)\)",
                r"**EBM (\1 interaksi)**",
                regex=True,
            )
            table.columns = [
                "Model",
                "Accuracy",
                "Precision",
                "Recall",
                "F1-score",
                "ROC-AUC",
            ]
            st.table(table, border="horizontal", hide_index=True)
            st.caption(
                "Hasil pada data uji. Precision, recall, dan F1-score "
                "dihitung untuk kelas Keluar."
            )


def render_individual(model, encoder, features, data):
    st.markdown("#### Analisis individual (local explanation)")
    st.caption(
        "Isi 13 data mahasiswa, termasuk 12 fitur terpenting model. "
        "23 fitur lain yang pengaruhnya kecil diisi otomatis dari dataset: "
        "median untuk angka dan modus untuk kategori."
    )

    # Form: halaman tidak memuat ulang setiap kali satu isian diubah
    with st.form("form_individual", border=False):
        values = get_manual_values()
        submitted = st.form_submit_button(
            "Analisis mahasiswa", type="primary", width="stretch"
        )

    if not submitted:
        return

    for sem in ("1", "2"):
        if values[f"approved_{sem}"] > values[f"enrolled_{sem}"]:
            st.error(
                f"MK lulus smt {sem} tidak boleh lebih banyak dari MK diambil "
                f"smt {sem}."
            )
            return

    # 1. Prediksi dan probabilitas
    input_df = build_input(data, features, values)
    prediction = encoder.inverse_transform(model.predict(input_df))[0]
    keluar_idx = list(encoder.classes_).index("Keluar")
    keluar_probability = float(model.predict_proba(input_df)[0][keluar_idx])

    # 2. Penjelasan lokal: kontribusi setiap fitur, lalu fitur yang paling
    # menurunkan dan paling menaikkan risiko
    exp_data = model.explain_local(input_df).data(0)
    names = exp_data["names"]
    scores = risk_scores(exp_data["scores"])
    ranked = sorted(zip(names, scores), key=lambda item: item[1])
    best_feature, worst_feature = ranked[0], ranked[-1]

    # 3. Tampilan hasil
    show_result(prediction, keluar_probability)
    left, right = st.columns([3, 2])

    with left, card("faktor", height="stretch"):
        st.markdown("##### Faktor penentu")
        plot_local_explanation(names, scores)
        st.caption(
            "Lima faktor dengan kontribusi terbesar terhadap hasil prediksi."
        )

    with right, card("tindak_lanjut", height="stretch"):
        st.markdown("##### Interpretasi")
        if prediction == "Keluar":
            st.write(
                "Model memprediksi mahasiswa ini berisiko **Keluar**. "
                "Faktor yang paling menaikkan risiko adalah "
                f"**{translate(worst_feature[0])}**, "
                "sehingga perlu diprioritaskan dalam pemantauan."
            )
        else:
            st.write(
                "Model memprediksi mahasiswa ini akan **Lulus**. "
                "Faktor yang paling menurunkan risiko adalah "
                f"**{translate(best_feature[0])}**."
            )

        st.markdown("##### Rekomendasi tindak lanjut")
        recs = recommendations(names, scores)
        if keluar_probability >= WARNING_LIMIT and recs:
            st.markdown("\n".join(f"- {r}" for r in recs))
        else:
            st.write(
                "Tidak ada tindakan khusus. Lanjutkan pemantauan rutin setiap "
                "semester."
            )
        st.caption(
            "Rekomendasi disusun dari faktor risiko terbesar dan perlu "
            "ditinjau oleh pihak akademik."
        )


# Penjelasan global: fitur yang paling penting bagi model pada seluruh data
# latih.
def render_global_analysis(model):
    st.markdown("#### Analisis global (feature importance)")
    st.caption(
        "Fitur yang paling berpengaruh terhadap prediksi model pada seluruh "
        "data latih."
    )

    global_exp = model.explain_global()
    data = global_exp.data()
    names = list(data["names"])
    # Fitur diurutkan dari skor kepentingan terbesar
    features_scores = sorted(
        zip(names, data["scores"]), key=lambda item: item[1], reverse=True
    )

    with card("penting"):
        st.markdown("##### 10 fitur paling berpengaruh")
        plot_bars(
            [translate(name) for name, _ in features_scores[:10]],
            [score for _, score in features_scores[:10]],
            [MODEL_COLORS["EBM"]] * 10,
            "Skor kepentingan (rata-rata nilai mutlak skor)",
            "Sepuluh fitur dengan skor kepentingan terbesar",
            digits=2,
        )
        st.caption("Skor menunjukkan besar pengaruh, bukan arahnya.")

    st.markdown("#### Arah pengaruh fitur utama")
    st.caption(
        "Di atas 0 menaikkan risiko Keluar, di bawah 0 menurunkannya. "
        "Area tipis menunjukkan rentang ketidakpastian."
    )
    # Fitur interaksi dilewati karena melibatkan dua fitur sekaligus
    main_effects = [
        name for name, _ in features_scores if " & " not in name
    ][:4]
    columns = st.columns(2)
    for i, name in enumerate(main_effects):
        with columns[i % 2], card(f"arah_{i}"):
            plot_shape(name, global_exp.data(names.index(name)))


def render_batch(model, encoder, features, data):
    st.markdown("#### Analisis batch (CSV)")
    st.caption(
        "Analisis banyak mahasiswa sekaligus. Unduh template, isi datanya, "
        "lalu unggah kembali."
    )

    template = make_template()
    with card("unggah"):
        st.download_button(
            label="Unduh template CSV",
            icon=":material/download:",
            data=template.to_csv(index=False).encode("utf-8"),
            file_name="template_edurisk.csv",
            mime="text/csv",
        )
        uploaded_file = st.file_uploader("Unggah file CSV", type=["csv"])

    if uploaded_file is None:
        return

    uploaded_df = pd.read_csv(uploaded_file)
    required_columns = [
        col for col in template.columns if col not in OPTIONAL_CSV_COLUMNS
    ]
    missing_columns = [
        col for col in required_columns if col not in uploaded_df.columns
    ]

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
        for col, key in OPTIONAL_CSV_COLUMNS.items():
            if col in uploaded_df.columns:
                values[key] = row_data[col]
        input_dfs.append(build_input(data, features, values).iloc[0])

    batch_df = pd.DataFrame(input_dfs)

    # Prediksi dilakukan sekaligus untuk semua baris
    pred_encoded = model.predict(batch_df)
    probabilities = model.predict_proba(batch_df)

    # Ambil Explain Local secara bulk/kolektif
    local_exps = model.explain_local(batch_df)

    keluar_idx = list(encoder.classes_).index('Keluar')

    results = []
    main_factors = []  # faktor terbesar setiap mahasiswa yang perlu diwaspadai
    for i in range(len(batch_df)):
        prediction = encoder.inverse_transform([pred_encoded[i]])[0]
        prob_keluar = probabilities[i][keluar_idx]

        # Ekstrak data penjelasan untuk baris ke-i
        exp_data = local_exps.data(i)
        names = exp_data['names']
        scores = risk_scores(exp_data['scores'])

        # Tiga fitur yang paling menaikkan risiko, dengan nama yang
        # diterjemahkan
        f_scores = sorted(zip(names, scores), key=lambda x: x[1], reverse=True)
        if prob_keluar >= WARNING_LIMIT:
            main_factors.append(translate(f_scores[0][0]))
        top_risk_features = [
            f"{translate(x[0])} ({signed(x[1])})"
            for x in f_scores[:3] if x[1] > 0
        ]

        results.append({
            "kode_anonim": f"MHS-{i + 1:03d}",
            "prediksi": prediction,
            # Dibatasi agar pembulatan tidak membuat prediksi terlihat pasti 0%
            # atau 100%
            "probabilitas_keluar": min(
                max(round(prob_keluar * 100, 2), 0.01), 99.99
            ),
            "tingkat_risiko": risk_level(prediction, prob_keluar),
            "indikator_risiko_xai": (
                " | ".join(top_risk_features)
                if top_risk_features else "Relatif aman"
            ),
            "rekomendasi_utama": (
                (
                    recommendations(names, scores, limit=1)
                    or ["Pemantauan rutin"]
                )[0]
                if prob_keluar >= WARNING_LIMIT
                else "Pemantauan rutin"
            ),
        })

    final_df = pd.DataFrame(results)
    final_df = final_df.sort_values(by="probabilitas_keluar", ascending=False)

    show_numbers([
        ("Total data", len(final_df), "mahasiswa"),
        (
            "Diprediksi keluar",
            (final_df["prediksi"] == "Keluar").sum(),
            "probabilitas keluar di atas 50%",
        ),
        (
            "Perlu diwaspadai",
            (final_df["probabilitas_keluar"] >= WARNING_LIMIT * 100).sum(),
            "probabilitas keluar mulai 40%",
        ),
    ])

    left, right = st.columns(2)
    with left, card("tingkat", height="stretch"):
        st.markdown("##### Tingkat risiko")
        levels = final_df["tingkat_risiko"].value_counts().reindex(
            LEVEL_COLORS, fill_value=0
        )
        plot_bars(
            list(levels.index),
            levels.tolist(),
            list(LEVEL_COLORS.values()),
            "Jumlah mahasiswa",
            "Jumlah mahasiswa pada setiap tingkat risiko",
        )
        st.caption(
            "Aman: probabilitas keluar di bawah 40%. Waspada: 40% sampai 50%. "
            "Risiko tinggi: di atas 50%."
        )
    with right, card("faktor_utama", height="stretch"):
        st.markdown("##### Faktor risiko utama")
        if main_factors:
            factors = pd.Series(main_factors).value_counts().head(5)
            plot_bars(
                list(factors.index),
                factors.tolist(),
                [RISK_COLOR] * len(factors),
                "Jumlah mahasiswa",
                "Faktor yang paling sering menjadi penyebab risiko terbesar",
            )
            st.caption(
                "Faktor terbesar setiap mahasiswa yang perlu diwaspadai, lima "
                "yang paling sering muncul."
            )
        else:
            st.write("Tidak ada mahasiswa yang perlu diwaspadai.")

    with card("prioritas"):
        st.markdown("##### Daftar prioritas pemantauan")
        st.dataframe(
            # Kolom probabilitas ditampilkan sebagai pecahan agar format
            # persennya mengikuti bahasa peramban
            final_df.drop(columns="tingkat_risiko").assign(
                probabilitas_keluar=final_df["probabilitas_keluar"] / 100
            ),
            width="stretch",
            height=min(40 + 80 * len(final_df), 362),
            hide_index=True,
            # Di atas 64 px teks panjang dilipat, tidak terpotong
            row_height=80,
            column_config={
                "kode_anonim": st.column_config.TextColumn("Kode", width=80),
                "prediksi": st.column_config.TextColumn("Prediksi", width=75),
                "probabilitas_keluar": st.column_config.ProgressColumn(
                    "Probabilitas keluar",
                    width=135,
                    format="percent",
                    min_value=0,
                    max_value=1,
                ),
                "indikator_risiko_xai": st.column_config.TextColumn(
                    "Indikator risiko (XAI)", width=235
                ),
                "rekomendasi_utama": st.column_config.TextColumn(
                    "Rekomendasi utama", width=240
                ),
            },
        )
        st.caption(
            "Indikator risiko berisi paling banyak tiga fitur yang paling "
            "menaikkan risiko Keluar."
        )
        st.download_button(
            label="Unduh hasil analisis",
            icon=":material/download:",
            data=final_df.to_csv(index=False).encode("utf-8"),
            file_name="hasil_analisis_batch_xai.csv",
            mime="text/csv",
        )


def main():
    st.html(Path("src/style.css"))
    st.html("""
    <header class="kepala">
      <p class="nama">EduRisk</p>
      <h1>Dashboard Evaluasi Risiko Studi Mahasiswa</h1>
      <p class="keterangan">Alat bantu evaluasi akademik menggunakan
      Explainable Boosting Machine (EBM) untuk memprediksi mahasiswa akan
      Lulus atau Keluar.</p>
    </header>
    """)

    model, encoder, features, data = load_assets()

    tab_overview, tab_individual, tab_global, tab_batch = st.tabs([
        "Ringkasan",
        "Analisis individual",
        "Analisis global",
        "Analisis batch"
    ])

    with tab_overview:
        render_overview(data, features)

    with tab_individual:
        render_individual(model, encoder, features, data)

    with tab_global:
        render_global_analysis(model)

    with tab_batch:
        render_batch(model, encoder, features, data)

    st.html(
        '<p class="kaki">Prototipe penelitian skripsi. Hasil prediksi adalah '
        'alat bantu, bukan keputusan akhir.</p>'
    )


if __name__ == "__main__":
    main()
