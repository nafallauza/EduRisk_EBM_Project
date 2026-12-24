"""Membuat grafik dan tabel BAB IV dari model yang sudah dilatih.

Jalankan setelah train_ebm.py.
"""
import ast
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    roc_curve,
    auc,
)
from sklearn.model_selection import train_test_split

DATA_PATH = "data/processed/student_data_processed.csv"
MODEL_DIR = "output/models"
REPORT_DIR = "output/reports"
FIG_DIR = "output/plots/skripsi"

INK, MUTED = "#0b0b0b", "#52514e"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": "#c9c8c3",
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#ecebe7",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def load_constant(name):
    # Konstanta diambil dari app.py agar sama dengan dashboard
    tree = ast.parse(open("src/app.py", encoding="utf-8").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id == name:
            return ast.literal_eval(node.value)


TRANSLATION = load_constant("FEATURE_TRANSLATION")
# Merah = Keluar atau menaikkan risiko, biru = Lulus atau menurunkan risiko,
# warna lain untuk setiap model
RISK, SAFE, COLORS = (
    load_constant("RISK_COLOR"),
    load_constant("SAFE_COLOR"),
    load_constant("MODEL_COLORS"),
)


def label(name):
    return " × ".join(
        TRANSLATION.get(part, part) for part in name.split(" & ")
    )


def comma(value, digits=3):
    # Format angka Indonesia: koma desimal dan tanda minus
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


class CommaFormatter(matplotlib.ticker.ScalarFormatter):
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def save(fig, name):
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(
                axis.get_major_formatter(), matplotlib.ticker.ScalarFormatter
            ):
                axis.set_major_formatter(CommaFormatter())
    fig.savefig(f"{FIG_DIR}/{name}")
    plt.close(fig)


def explore(df):
    # Tabel dan grafik eksplorasi data menurut status mahasiswa
    status = df["status_mahasiswa"]
    dropout = status.eq("Keluar")
    grade_2 = "Curricular units 2nd sem (grade)"

    columns = [
        "Curricular units 1st sem (approved)",
        "Curricular units 2nd sem (approved)",
        "Curricular units 1st sem (grade)",
        grade_2,
        "Admission grade",
        "Age at enrollment",
        "Tuition fees up to date",
        "Scholarship holder",
        "Debtor",
    ]
    df.groupby("status_mahasiswa")[columns].mean().T[
        ["Lulus", "Keluar"]
    ].round(4).to_csv(f"{REPORT_DIR}/tabel_perbandingan_fitur.csv")

    # Gambar: sebaran nilai semester 2 (nilai yang mungkin hanya 0 atau 10
    # sampai 20)
    groups = pd.cut(
        df[grade_2],
        [-1, 0, 11, 12, 13, 14, 15, 20],
        labels=["0", "10–11", "11–12", "12–13", "13–14", "14–15", ">15"],
    )
    share = pd.crosstab(groups, status, normalize="columns") * 100
    x = np.arange(len(share))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for offset, name, color in ((-0.2, "Lulus", SAFE), (0.2, "Keluar", RISK)):
        bars = ax.bar(x + offset, share[name], 0.37, color=color, label=name)
        ax.bar_label(
            bars,
            [comma(v, 1) for v in share[name]],
            padding=2,
            fontsize=8,
            color=INK,
        )
    ax.set_xticks(x, share.index)
    ax.set_ylim(0, 58)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Nilai rata-rata semester 2 (skala 0–20)")
    ax.set_ylabel("Persentase mahasiswa (%)")
    ax.legend(frameon=False, title="Status")
    save(fig, "4_eda_nilai.png")

    # Gambar: proporsi Keluar menurut usia saat masuk
    ages = pd.cut(
        df["Age at enrollment"],
        [16, 18, 20, 25, 30, 70],
        labels=["≤18", "19–20", "21–25", "26–30", ">30"],
    )
    age = dropout.groupby(ages, observed=True).agg(["size", "mean"])
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    bars = ax.bar(range(len(age)), age["mean"] * 100, 0.6, color=RISK)
    ax.bar_label(
        bars,
        [comma(v * 100, 1) + "%" for v in age["mean"]],
        padding=2,
        fontsize=9,
        color=INK,
    )
    ax.set_xticks(
        range(len(age)),
        [
            f"{i}\n(n = {f'{n:,}'.replace(',', '.')})"
            for i, n in age["size"].items()
        ],
    )
    ax.set_ylim(0, 80)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Usia saat masuk (tahun)")
    ax.set_ylabel("Mahasiswa Keluar (%)")
    save(fig, "4_eda_usia.png")

    # Gambar: korelasi antarfitur utama dan status Keluar
    names = {
        "Curricular units 1st sem (approved)": "MK lulus smt 1",
        "Curricular units 1st sem (grade)": "Nilai smt 1",
        "Curricular units 2nd sem (enrolled)": "MK diambil smt 2",
        "Curricular units 2nd sem (approved)": "MK lulus smt 2",
        grade_2: "Nilai smt 2",
        "Admission grade": "Nilai masuk",
        "Age at enrollment": "Usia masuk",
    }
    corr = df[list(names)].rename(columns=names).assign(
        **{"Status Keluar": dropout.astype(int)}
    ).corr()
    corr = corr.where(np.tril(np.ones(corr.shape, bool), -1)).iloc[1:, :-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "d", [SAFE, "#efefef", RISK]
    )
    image = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    for i, j in np.argwhere(corr.notna().to_numpy()):
        value = corr.iat[i, j]
        ax.text(
            j,
            i,
            comma(value, 2),
            ha="center",
            va="center",
            fontsize=9,
            color=INK,
        )
    ax.set_xticks(range(corr.shape[1]), corr.columns, rotation=30, ha="right")
    ax.set_yticks(range(corr.shape[0]), corr.index)
    ax.grid(False)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(image, ax=ax, shrink=0.85, ticks=[-1, -0.5, 0, 0.5, 1])
    bar.set_label("Koefisien korelasi")
    bar.outline.set_visible(False)
    save(fig, "4_eda_korelasi.png")


def test_dashboard(full_prediction):
    # Tabel dan grafik hasil tests/uji_data_uji.py, yaitu mode individual dan
    # mode batch pada data uji
    test = pd.read_csv(f"{REPORT_DIR}/uji_individual_batch.csv")
    actual = test["status_sebenarnya"]
    rows = {}
    for name, pred in (
        ("Semua 36 fitur", full_prediction),
        ("Mode individual (13 isian)", test["prediksi_individual"]),
        ("Mode batch (13 isian)", test["prediksi_batch"]),
    ):
        rows[name] = {
            "Accuracy": accuracy_score(actual, pred),
            "Precision": precision_score(actual, pred, pos_label="Keluar"),
            "Recall": recall_score(actual, pred, pos_label="Keluar"),
            "F1-score": f1_score(actual, pred, pos_label="Keluar"),
            "Keluar terlewat": int(
                ((actual == "Keluar") & (pred == "Lulus")).sum()
            ),
        }
    modes = pd.DataFrame(rows).T
    modes.to_csv(
        f"{REPORT_DIR}/tabel_uji_isian_dashboard.csv", index_label="Skenario"
    )

    # Gambar: performa kedua mode dibandingkan dengan model yang menerima
    # seluruh fitur
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for offset, name, color in zip(
        (-0.29, 0, 0.29), modes.index, ("#A79FAA", COLORS["EBM"], "#CC8ACD")
    ):
        values = modes.loc[name].iloc[:4]
        bars = ax.bar(x + offset, values, 0.27, color=color, label=name)
        ax.bar_label(
            bars,
            [comma(v) for v in values],
            padding=2,
            fontsize=7.5,
            color=INK,
        )
    ax.set_xticks(x, modes.columns[:4])
    ax.set_ylim(0, 1.05)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Nilai pada data uji")
    ax.legend(
        frameon=False,
        ncols=3,
        fontsize=9,
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        columnspacing=1.2,
    )
    save(fig, "4_uji_mode.png")

    # Gambar: status sebenarnya pada setiap tingkat risiko yang ditampilkan
    # dashboard
    levels = pd.crosstab(test["tingkat_risiko"], actual).loc[
        ["aman", "waspada", "risiko tinggi"], ["Lulus", "Keluar"]
    ]
    levels.to_csv(f"{REPORT_DIR}/tabel_tingkat_risiko.csv")
    total = levels.sum(axis=1)
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for offset, name, color in ((-0.2, "Lulus", SAFE), (0.2, "Keluar", RISK)):
        bars = ax.bar(x + offset, levels[name], 0.38, color=color, label=name)
        texts = [
            f"{n}\n({comma(n / t * 100, 1)}%)"
            for n, t in zip(levels[name], total)
        ]
        ax.bar_label(bars, texts, padding=2, fontsize=9, color=INK)
    ax.set_xticks(
        x, [f"{level.capitalize()}\n(n = {n})" for level, n in total.items()]
    )
    ax.set_ylim(0, 500)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Tingkat risiko pada dashboard")
    ax.set_ylabel("Jumlah mahasiswa")
    ax.legend(frameon=False, title="Status sebenarnya", loc="upper center")
    save(fig, "4_tingkat_risiko.png")
    return modes


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    model = joblib.load(f"{MODEL_DIR}/ebm_model.pkl")
    encoder = joblib.load(f"{MODEL_DIR}/label_encoder.pkl")
    features = joblib.load(f"{MODEL_DIR}/feature_columns.pkl")
    baselines = joblib.load(f"{MODEL_DIR}/baseline_models.pkl")

    X, y = df[features], encoder.transform(df["status_mahasiswa"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    keluar = list(encoder.classes_).index("Keluar")

    explore(df)

    # Tabel: pembagian data
    split = pd.DataFrame({
        "Data": ["Latih", "Uji"],
        "Lulus": [
            int((y_train != keluar).sum()), int((y_test != keluar).sum())
        ],
        "Keluar": [
            int((y_train == keluar).sum()), int((y_test == keluar).sum())
        ],
    })
    split["Jumlah"] = split["Lulus"] + split["Keluar"]
    split.to_csv(f"{REPORT_DIR}/tabel_pembagian_data.csv", index=False)

    # Gambar: hasil CV per jumlah interaksi
    cv = pd.read_csv(f"{REPORT_DIR}/cv_results.csv")
    ebm_cv = cv[cv["Model"].str.startswith("EBM")].copy()
    ebm_cv["interaksi"] = ebm_cv["Model"].str.extract(r"(\d+)\)").astype(int)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.errorbar(
        ebm_cv["interaksi"],
        ebm_cv["f1_keluar_mean"],
        yerr=ebm_cv["f1_keluar_std"],
        color=COLORS["EBM"],
        lw=2,
        marker="o",
        ms=8,
        capsize=4,
        mec="white",
        mew=1.5,
    )
    best = ebm_cv.loc[ebm_cv["f1_keluar_mean"].idxmax()]
    ax.annotate(
        comma(best["f1_keluar_mean"]),
        (best["interaksi"], best["f1_keluar_mean"]),
        textcoords="offset points",
        xytext=(-10, 6),
        ha="right",
        color=INK,
    )
    ax.set_xticks(ebm_cv["interaksi"])
    ax.set_xlabel("Jumlah interaksi EBM")
    ax.set_ylabel("F1-score kelas Keluar (rata-rata 5-fold)")
    save(fig, "4_cv_interaksi.png")

    # Gambar: kurva ROC semua model dengan Keluar sebagai kelas positif
    # (titiknya disimpan untuk dashboard)
    probs = {
        name: m.predict_proba(X_test)[:, keluar]
        for name, m in {"EBM": model, **baselines}.items()
    }
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    curves = []
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y_test == keluar, p)
        ax.plot(
            fpr,
            tpr,
            color=COLORS[name],
            lw=2,
            label=f"{name} (AUC = {comma(auc(fpr, tpr))})",
        )
        curves.append(
            pd.DataFrame({
                "model": name,
                "auc": auc(fpr, tpr),
                "urutan": range(len(fpr)),
                "fpr": fpr,
                "tpr": tpr,
            })
        )
    pd.concat(curves).round(4).to_csv(
        f"{REPORT_DIR}/kurva_roc.csv", index=False
    )
    ax.plot([0, 1], [0, 1], color="#c9c8c3", lw=1, ls="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", frameon=False)
    save(fig, "4_kurva_roc.png")

    # Tabel: performa pada data latih dan data uji (pemeriksaan overfitting)
    rows = []
    for name, m in {"EBM": model, **baselines}.items():
        scores = []
        for inputs, actual in ((X_train, y_train), (X_test, y_test)):
            predicted = m.predict(inputs)
            scores += [
                accuracy_score(actual, predicted),
                f1_score(actual == keluar, predicted == keluar),
            ]
        rows.append([name, *scores, scores[1] - scores[3]])
    pd.DataFrame(rows, columns=[
        "Model", "Accuracy latih", "F1 latih", "Accuracy uji", "F1 uji",
        "Penurunan F1",
    ]).round(4).to_csv(f"{REPORT_DIR}/tabel_data_latih_uji.csv", index=False)

    # Gambar: confusion matrix EBM
    y_pred = model.predict(X_test)
    order = [keluar, 1 - keluar]
    cm = confusion_matrix(y_test, y_pred, labels=order)
    names = [encoder.classes_[i] for i in order]
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(
        cm,
        cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
            "b", ["#f8f1f8", COLORS["EBM"]]
        ),
    )
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
                fontsize=14,
                color="white" if cm[i, j] > 0.7 * cm.max() else INK,
            )
    ax.set_xticks([0, 1], [f"Prediksi {n}" for n in names])
    ax.set_yticks([0, 1], [f"Aktual {n}" for n in names])
    for side in ax.spines.values():
        side.set_visible(False)
    save(fig, "4_confusion_matrix_ebm.png")

    # Gambar dan tabel: 10 fitur terpenting
    imp = pd.DataFrame({
        "Fitur": model.term_names_, "Skor": model.term_importances()
    }).sort_values("Skor", ascending=False)
    imp["Nama"] = imp["Fitur"].map(label)
    imp["Persen"] = imp["Skor"] / imp["Skor"].sum() * 100
    imp.head(10).to_csv(f"{REPORT_DIR}/tabel_fitur_teratas.csv", index=False)
    top = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.barh(top["Nama"], top["Skor"], color=COLORS["EBM"], height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Skor kepentingan (rata-rata nilai mutlak skor)")
    save(fig, "4_fitur_teratas.png")

    # Gambar: arah pengaruh 4 fitur utama (shape function)
    glob = model.explain_global()
    main_terms = [n for n in imp["Fitur"] if " & " not in n][:4]
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.6))
    for ax, term in zip(axes.flat, main_terms):
        d = glob.data(model.term_names_.index(term))
        # Skor dibalik agar nilai positif berarti menaikkan risiko Keluar
        score = -np.asarray(d["scores"])
        if X_train[term].nunique() == 2:
            ax.bar(
                ["Tidak", "Ya"],
                score[[0, -1]],
                color=[RISK if s > 0 else SAFE for s in score[[0, -1]]],
                width=0.5,
            )
        elif d.get("type") == "categorical" or len(d["names"]) == len(score):
            ax.bar(
                [str(n) for n in d["names"]],
                score,
                color=[RISK if s > 0 else SAFE for s in score],
                width=0.6,
            )
        else:
            ax.stairs(
                score, d["names"], baseline=None, color=COLORS["EBM"], lw=2
            )
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(label(term), fontsize=10, color=INK)
    fig.supylabel("Kontribusi ke risiko Keluar (log-odds)", fontsize=10)
    fig.tight_layout()
    save(fig, "4_arah_pengaruh.png")

    # Gambar: penjelasan lokal satu mahasiswa yang diprediksi Keluar
    prob_keluar = model.predict_proba(X_test)[:, keluar]
    idx = int(
        np.argmax(
            np.where(y_test == keluar, prob_keluar, -1) * (prob_keluar < 0.95)
        )
    )
    local = model.explain_local(X_test.iloc[[idx]], y_test[[idx]]).data(0)
    contrib = pd.DataFrame({
        "Nama": [label(n) for n in local["names"]],
        "Skor": -np.asarray(local["scores"]),
    })
    contrib = contrib.reindex(
        contrib["Skor"].abs().sort_values(ascending=False).index
    ).head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.barh(
        contrib["Nama"],
        contrib["Skor"],
        color=[RISK if s > 0 else SAFE for s in contrib["Skor"]],
        height=0.6,
    )
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Kontribusi ke risiko Keluar (log-odds)")
    ax.set_title(
        f"Probabilitas Keluar: {comma(prob_keluar[idx] * 100, 1)}%",
        fontsize=10,
        color=INK,
        loc="left",
    )
    save(fig, "4_penjelasan_lokal.png")
    pd.DataFrame({
        "indeks_data_uji": [idx], "prob_keluar": [prob_keluar[idx]]
    }).to_csv(f"{REPORT_DIR}/contoh_lokal.csv", index=False)

    modes = test_dashboard(encoder.inverse_transform(y_pred))

    print(split.to_string(index=False))
    print(
        imp.head(10)[
            ["Nama", "Skor", "Persen"]
        ].round(3).to_string(index=False)
    )
    print(modes.round(4).to_string())
    print(
        "Contoh lokal: indeks", idx, "prob keluar", round(prob_keluar[idx], 3)
    )
    print(f"Grafik tersimpan di {FIG_DIR}")


if __name__ == "__main__":
    main()
