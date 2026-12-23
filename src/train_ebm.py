import os
import warnings
import joblib
import pandas as pd
import mlflow
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    make_scorer,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from interpret.glassbox import ExplainableBoostingClassifier


warnings.filterwarnings("ignore")


DATA_PATH = "data/processed/student_data_processed.csv"

MODEL_DIR = "output/models"
REPORT_DIR = "output/reports"
PLOT_DIR = "output/plots"
EXP_DIR = "output/experiments"

MODEL_PATH = f"{MODEL_DIR}/ebm_model.pkl"
BASELINE_PATH = f"{MODEL_DIR}/baseline_models.pkl"
ENCODER_PATH = f"{MODEL_DIR}/label_encoder.pkl"
FEATURE_PATH = f"{MODEL_DIR}/feature_columns.pkl"
METRICS_PATH = f"{REPORT_DIR}/training_metrics.txt"
COMPARISON_PATH = f"{REPORT_DIR}/model_comparison.csv"
REPORT_PATH = f"{REPORT_DIR}/classification_report_train.txt"
CV_RESULTS_PATH = f"{REPORT_DIR}/cv_results.csv"
THRESHOLD_PATH = f"{REPORT_DIR}/threshold_analysis.csv"

# Kelas positif = Keluar, karena kelas inilah yang ingin dideteksi
POSITIVE_CLASS = "Keluar"
CV_FOLDS = 5
THRESHOLD_LIST = [0.5, 0.4, 0.35, 0.3]


PARAMETER_LIST = [
    {
        "name": "ebm_interaction_5",
        "interactions": 5
    },
    {
        "name": "ebm_interaction_10",
        "interactions": 10
    },
    {
        "name": "ebm_interaction_15",
        "interactions": 15
    },
    {
        "name": "ebm_interaction_20",
        "interactions": 20
    },
    {
        "name": "ebm_interaction_30",
        "interactions": 30
    }
]


def build_ebm_model(params):
    return ExplainableBoostingClassifier(
        random_state=42,
        interactions=params["interactions"]
    )


def get_metrics(y_true, y_pred, y_prob, pos_label):
    # Precision, recall, dan F1 dihitung untuk kelas Keluar saja (bukan
    # rata-rata weighted)
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision (Keluar)": precision_score(
            y_true, y_pred, pos_label=pos_label, zero_division=0
        ),
        "Recall (Keluar)": recall_score(
            y_true, y_pred, pos_label=pos_label, zero_division=0
        ),
        "F1 (Keluar)": f1_score(
            y_true, y_pred, pos_label=pos_label, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
    }


def mlflow_key(prefix, name):
    # MLflow tidak menerima tanda kurung pada nama metrik
    name = name.lower().replace(" (keluar)", "_keluar").replace("-", "_")
    return f"{prefix}_{name}"


def get_cv_scores(model, X_train, y_train, pos_label):
    # Stratified 5-fold CV hanya pada data latih; data uji tidak dipakai untuk
    # memilih model
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "f1_keluar": make_scorer(f1_score, pos_label=pos_label),
        "roc_auc": "roc_auc"
    }
    scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring)

    result = {}
    for key in scoring:
        result[f"{key}_mean"] = scores[f"test_{key}"].mean()
        result[f"{key}_std"] = scores[f"test_{key}"].std()
    return result


def plot_and_log_confusion_matrix(
    y_true, y_pred, classes, title, output_name, target_dir
):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(cmap="Blues")
    plt.title(title)
    plt.tight_layout()
    plot_path = f"{target_dir}/{output_name}"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    mlflow.log_artifact(plot_path)


def plot_and_log_roc_curve(y_true, y_prob, output_name, target_dir):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(
        fpr,
        tpr,
        color='darkorange',
        lw=2,
        label=f'ROC curve (area = {roc_auc:.2f})',
    )
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.tight_layout()

    plot_path = f"{target_dir}/{output_name}"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    mlflow.log_artifact(plot_path)


def plot_and_log_combined_roc_curve(
    y_true, y_probs_dict, output_name, target_dir
):
    plt.figure(figsize=(8, 6))

    for name, y_prob in y_probs_dict.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {roc_auc:.3f})')

    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Combined ROC Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()

    plot_path = f"{target_dir}/{output_name}"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    mlflow.log_artifact(plot_path)


def plot_and_log_model_comparison(comparison_df, output_name, target_dir):
    metrics = [
        'Accuracy',
        'Precision (Keluar)',
        'Recall (Keluar)',
        'F1 (Keluar)',
        'ROC-AUC',
    ]
    df_plot = comparison_df.set_index('Model')[metrics]

    ax = df_plot.plot(kind='bar', figsize=(10, 6), width=0.8)
    plt.title("Model Performance Comparison (Evaluation Metrics)")
    plt.ylabel("Score")
    plt.ylim(0, 1.15)
    plt.xticks(rotation=15, ha='right')
    plt.legend(loc='upper right', bbox_to_anchor=(1, 1), ncol=3)
    plt.tight_layout()

    plot_path = f"{target_dir}/{output_name}"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    mlflow.log_artifact(plot_path)


def plot_and_log_feature_importance(
    model, title, output_name, csv_name, target_dir
):
    global_explanation = model.explain_global()
    global_data = global_explanation.data()

    feature_importance = pd.DataFrame({
        "Feature": global_data["names"],
        "Importance": global_data["scores"]
    }).sort_values(by="Importance", ascending=False)

    csv_path = f"{target_dir}/{csv_name}"
    feature_importance.to_csv(csv_path, index=False)
    mlflow.log_artifact(csv_path)

    top_features = feature_importance.head(10).sort_values(
        by="Importance", ascending=True
    )
    plt.figure(figsize=(10, 6))
    plt.barh(
        top_features["Feature"], top_features["Importance"], color='#66b3ff'
    )
    plt.title(title)
    plt.xlabel("Mean Absolute Score")
    plt.tight_layout()

    plot_path = f"{target_dir}/{output_name}"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    mlflow.log_artifact(plot_path)


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(EXP_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    target_column = "status_mahasiswa"

    if target_column not in df.columns:
        raise ValueError(
            "Kolom target 'status_mahasiswa' tidak ditemukan. Jalankan ulang "
            "prepare.py versi 2 kelas."
        )

    X = df.drop(columns=[target_column])
    y = df[target_column]

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    print("Mapping label:")
    for index, label in enumerate(label_encoder.classes_):
        print(f"{index} = {label}")

    keluar = list(label_encoder.classes_).index(POSITIVE_CLASS)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    mlflow.set_experiment("edurisk_ebm_binary_experiment")

    # Menyiapkan dictionary untuk menampung probabilitas untuk ROC Gabungan
    y_probs_all_models = {}

    # 1. Training Baseline Models
    print("\n--- Training Baseline Models ---")
    baselines = {
        # LR sensitif terhadap skala fitur, jadi distandarkan dulu agar
        # perbandingan adil
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(random_state=42, max_iter=1000),
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
    }

    baseline_results = []
    cv_results = []
    trained_baselines = {}

    for name, model in baselines.items():
        print(f"Melatih {name}...")

        with mlflow.start_run(
            run_name=f"baseline_{name.lower().replace(' ', '_')}"
        ):
            cv_scores = get_cv_scores(model, X_train, y_train, keluar)
            cv_results.append({"Model": name, **cv_scores})

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]

            y_probs_all_models[name] = y_prob

            metrics = get_metrics(y_test, y_pred, y_prob, keluar)
            trained_baselines[name] = model

            baseline_results.append({"Model": name, **metrics})

            # MLflow Logging untuk Baseline
            mlflow.log_param("model_type", name)
            mlflow.log_param("is_baseline", True)

            mlflow.log_metrics({
                f"cv_{key}": value for key, value in cv_scores.items()
            })
            mlflow.log_metrics({
                mlflow_key("test", key): value
                for key, value in metrics.items()
            })

            # Confusion matrix baseline tetap di PLOT_DIR untuk skripsi
            plot_and_log_confusion_matrix(
                y_test, y_pred, label_encoder.classes_,
                f"Confusion Matrix - {name}",
                f"cm_baseline_{name.lower().replace(' ', '_')}.png",
                PLOT_DIR
            )
            # Kurva ROC individual baseline dipindah ke EXP_DIR agar rapi
            plot_and_log_roc_curve(
                y_test, y_prob,
                f"roc_baseline_{name.lower().replace(' ', '_')}.png",
                EXP_DIR
            )

            # Log Model
            mlflow.sklearn.log_model(
                model, "model", serialization_format="cloudpickle"
            )

    joblib.dump(trained_baselines, BASELINE_PATH)

    # 2. Pemilihan jumlah interaksi EBM dengan 5-fold CV pada data latih
    print("\n--- Pemilihan Parameter EBM (5-fold CV) ---")
    best_params = None
    best_cv = None

    for number, params in enumerate(PARAMETER_LIST, start=1):
        print(f"\nPercobaan {number}: {params['name']}")

        with mlflow.start_run(run_name=params["name"]):
            cv_scores = get_cv_scores(
                build_ebm_model(params), X_train, y_train, keluar
            )
            cv_results.append({
                "Model": f"EBM ({params['name']})", **cv_scores
            })

            mlflow.log_param("model", "ExplainableBoostingClassifier")
            mlflow.log_param("target", "Lulus_vs_Keluar")
            mlflow.log_param("cv_folds", CV_FOLDS)
            mlflow.log_param("random_state", 42)
            mlflow.log_param("interactions", params["interactions"])
            mlflow.log_param("is_baseline", False)
            mlflow.log_metrics({
                f"cv_{key}": value for key, value in cv_scores.items()
            })

        print(
            f"CV F1 (Keluar): {cv_scores['f1_keluar_mean']:.4f} ± "
            f"{cv_scores['f1_keluar_std']:.4f}"
        )

        if (
            best_cv is None
            or cv_scores["f1_keluar_mean"] > best_cv["f1_keluar_mean"]
        ):
            best_params = params
            best_cv = cv_scores

    # 3. Melatih EBM terpilih dengan seluruh data latih, lalu diuji sekali pada
    # data uji
    print(f"\nEBM terpilih: {best_params['name']}")
    best_model = build_ebm_model(best_params)

    with mlflow.start_run(run_name=f"final_{best_params['name']}"):
        best_model.fit(X_train, y_train)
        best_prediction = best_model.predict(X_test)
        best_prob = best_model.predict_proba(X_test)[:, 1]
        best_result = get_metrics(y_test, best_prediction, best_prob, keluar)

        mlflow.log_param("interactions", best_params["interactions"])
        mlflow.log_metrics({
            mlflow_key("test", key): value
            for key, value in best_result.items()
        })
        mlflow.sklearn.log_model(
            best_model, "model", serialization_format="cloudpickle"
        )

    # Analisis ambang probabilitas: hanya untuk melihat dampaknya, bukan untuk
    # memilih model
    prob_keluar = best_model.predict_proba(X_test)[:, keluar]
    actual_keluar = y_test == keluar
    threshold_rows = []
    for threshold in THRESHOLD_LIST:
        flagged = prob_keluar >= threshold
        threshold_rows.append({
            "Threshold": threshold,
            "Ditandai Keluar": int(flagged.sum()),
            "Precision (Keluar)": precision_score(
                actual_keluar, flagged, zero_division=0
            ),
            "Recall (Keluar)": recall_score(
                actual_keluar, flagged, zero_division=0
            ),
            "F1 (Keluar)": f1_score(actual_keluar, flagged, zero_division=0),
        })
    threshold_df = pd.DataFrame(threshold_rows)
    threshold_df.to_csv(THRESHOLD_PATH, index=False)

    cv_df = pd.DataFrame(cv_results)
    cv_df.to_csv(CV_RESULTS_PATH, index=False)

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(label_encoder, ENCODER_PATH)
    joblib.dump(X.columns.tolist(), FEATURE_PATH)

    # Tambahkan probabilitas EBM Terbaik ke dictionary untuk ROC Gabungan
    y_probs_all_models["EBM (Best Model)"] = best_prob

    # Menambahkan EBM Terbaik ke hasil komparasi
    baseline_results.append({
        "Model": f"EBM ({best_params['name']})", **best_result
    })

    # Menyimpan perbandingan ke CSV
    comparison_df = pd.DataFrame(baseline_results)
    comparison_df = comparison_df.sort_values(
        by="F1 (Keluar)", ascending=False
    )
    comparison_df.to_csv(COMPARISON_PATH, index=False)

    report = classification_report(
        y_test,
        best_prediction,
        target_names=label_encoder.classes_,
        zero_division=0
    )

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        file.write("HASIL TRAINING MODEL EBM\n")
        file.write("========================\n")
        file.write("Target        : Lulus vs Keluar\n")
        file.write(f"Model terbaik : {best_params['name']}\n")
        file.write(f"Parameter     : {best_params}\n")
        file.write(
            f"Dipilih dari  : F1 (Keluar) rata-rata {CV_FOLDS}-fold CV pada "
            "data latih\n"
        )
        file.write(
            f"CV F1 (Keluar): {best_cv['f1_keluar_mean']:.4f} ± "
            f"{best_cv['f1_keluar_std']:.4f}\n\n"
        )
        file.write("Hasil pada data uji (kelas positif = Keluar):\n")
        for key, value in best_result.items():
            file.write(f"{key:<20}: {value:.4f}\n")

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write("CLASSIFICATION REPORT MODEL EBM\n")
        file.write("================================\n\n")
        file.write(report)

    # 4. Mencatat hasil akhir dan membuat grafik perbandingan
    with mlflow.start_run(run_name="final_model_comparison"):
        mlflow.log_artifact(COMPARISON_PATH)
        mlflow.log_artifact(METRICS_PATH)
        mlflow.log_artifact(REPORT_PATH)
        mlflow.log_artifact(CV_RESULTS_PATH)
        mlflow.log_artifact(THRESHOLD_PATH)

        # Simpan grafik gabungan komparasi ke PLOT_DIR
        plot_and_log_combined_roc_curve(
            y_test, y_probs_all_models, "combined_roc_curve.png", PLOT_DIR
        )
        plot_and_log_model_comparison(
            comparison_df, "model_comparison_chart.png", PLOT_DIR
        )

        # Ekstrak Confusion Matrix dan Feature Importance dari EBM Terbaik ke
        # PLOT_DIR
        plot_and_log_confusion_matrix(
            y_test, best_prediction, label_encoder.classes_,
            f"Confusion Matrix - EBM Final",
            "cm_ebm_final.png", PLOT_DIR
        )
        plot_and_log_feature_importance(
            best_model,
            "Top 10 Feature Importance - EBM Final",
            "fi_ebm_final.png",
            "fi_ebm_final.csv",
            PLOT_DIR
        )

    print("\n===============================")
    print("Model terbaik berhasil disimpan.")
    print(f"Model terbaik : {best_params['name']}")
    for key, value in best_result.items():
        print(f"{key:<20}: {value:.4f}")

    print("\nHasil 5-fold CV (data latih):")
    print(cv_df.round(4).to_string(index=False))
    print("\nAnalisis ambang probabilitas (data uji):")
    print(threshold_df.round(4).to_string(index=False))

    print("\nClassification report (EBM):")
    print(report)

    print("\nPerbandingan Model Tersimpan di:")
    print(f"- {COMPARISON_PATH}")
    print("\nModel Baselines Tersimpan di:")
    print(f"- {BASELINE_PATH}")
    print(f"\nVisualisasi Skripsi Tersimpan di: {PLOT_DIR}")
    print(f"Riwayat Visualisasi Iterasi Tersimpan di: {EXP_DIR}")


if __name__ == "__main__":
    main()
