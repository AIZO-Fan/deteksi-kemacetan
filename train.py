"""
Modul Pelatihan & Evaluasi Model Machine Learning Klasik
Model yang dilatih:
1. K-Nearest Neighbors (KNN)
2. Support Vector Machine (SVM RBF) dengan probabilitas
3. Random Forest Classifier
"""
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, Tuple

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Backend tanpa GUI
import matplotlib.pyplot as plt
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import config
import features


def load_dataset() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Memuat dataset dari file features.npz yang telah diekstrak.
    Mengelompokkan data menjadi (X_train, y_train, X_test, y_test, paths_test, class_names).
    Jika ada data validation, digabung ke train untuk cross-validation 5-fold yang optimal.
    """
    if not config.FEATURES_PATH.exists():
        print(f"[INFO] File fitur {config.FEATURES_PATH} belum ada. Melakukan ekstraksi sekarang...")
        features.extract_and_save_dataset(force=False)

    data = np.load(config.FEATURES_PATH, allow_pickle=True)
    X = data["X"]
    y = data["y"]
    splits = data["split"]
    paths = data["paths"]

    train_mask = (splits == "train") | (splits == "val")
    test_mask = (splits == "test")

    # Jika split test tidak ditemukan, buat split stratified 80/20
    if not np.any(test_mask):
        from sklearn.model_selection import train_test_split
        print("[INFO] Split test tidak ditemukan dalam data, membuat split stratified 80/20...")
        indices = np.arange(len(y))
        train_idx, test_idx = train_test_split(indices, test_size=0.2, stratify=y, random_state=config.RANDOM_STATE)
        train_mask = np.zeros(len(y), dtype=bool)
        test_mask = np.zeros(len(y), dtype=bool)
        train_mask[train_idx] = True
        test_mask[test_idx] = True

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    paths_test = paths[test_mask]

    classes = np.unique(y_train)
    print(f"[INFO] Data latih (Train + Val): {len(X_train)} sampel")
    print(f"[INFO] Data uji (Test): {len(X_test)} sampel")
    print(f"[INFO] Kelas target ({len(classes)}): {classes.tolist()}")

    return X_train, y_train, X_test, y_test, paths_test, classes


def train_and_tune_models(X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, GridSearchCV]:
    """
    Melatih 3 model ML klasik menggunakan Pipeline (StandardScaler + Model)
    dan hyperparameter tuning dengan GridSearchCV (5-fold CV, scoring='f1_macro').
    """
    pipelines_and_grids = {
        "K-Nearest Neighbors (KNN)": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier())
            ]),
            {
                "model__n_neighbors": [3, 5, 7, 9],
                "model__weights": ["uniform", "distance"]
            }
        ),
        "Support Vector Machine (SVM RBF)": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("model", SVC(kernel="rbf", probability=True, random_state=config.RANDOM_STATE))
            ]),
            {
                "model__C": [1.0, 10.0, 50.0],
                "model__gamma": ["scale", "auto"],
                "model__class_weight": ["balanced"]
            }
        ),
        "Random Forest": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("model", RandomForestClassifier(random_state=config.RANDOM_STATE, n_jobs=-1))
            ]),
            {
                "model__n_estimators": [100, 200],
                "model__max_depth": [None, 15, 25],
                "model__class_weight": ["balanced", "balanced_subsample"]
            }
        )
    }

    fitted_grids = {}

    for name, (pipeline, param_grid) in pipelines_and_grids.items():
        print(f"\n[TUNING] Memulai GridSearchCV untuk {name} (cv=5, scoring='f1_macro')...")
        start_t = time.time()
        grid = GridSearchCV(
            pipeline,
            param_grid=param_grid,
            cv=5,
            scoring="f1_macro",
            n_jobs=-1,
            refit=True,
            verbose=1
        )
        grid.fit(X_train, y_train)
        duration = time.time() - start_t

        best_score = grid.best_score_
        best_std = grid.cv_results_["std_test_score"][grid.best_index_]
        print(f"[SELESAI] {name} selesai dalam {duration:.1f}s")
        print(f"  CV F1-Macro Terbaik: {best_score:.4f} (+/- {best_std:.4f})")
        print(f"  Parameter Terbaik  : {grid.best_params_}")

        fitted_grids[name] = grid

    return fitted_grids


def evaluate_models(
    fitted_grids: Dict[str, GridSearchCV],
    X_test: np.ndarray,
    y_test: np.ndarray,
    classes: np.ndarray
) -> Tuple[pd.DataFrame, Dict[str, Any], str]:
    """
    Mengevaluasi semua model HANYA pada data test:
    - Akurasi
    - Macro-F1, Weighted-F1
    - Precision & Recall per kelas
    - Memilih model terbaik berdasarkan CV score (bukan test score)
    """
    comparison_rows = []
    eval_details = {}
    best_cv_score = -1.0
    best_model_name = ""

    for name, grid in fitted_grids.items():
        best_estimator = grid.best_estimator_
        y_pred = best_estimator.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        macro_prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        macro_rec = recall_score(y_test, y_pred, average="macro", zero_division=0)

        cv_mean = grid.best_score_
        cv_std = grid.cv_results_["std_test_score"][grid.best_index_]

        rep_dict = classification_report(y_test, y_pred, target_names=classes, output_dict=True, zero_division=0)
        rep_str = classification_report(y_test, y_pred, target_names=classes, zero_division=0)

        comparison_rows.append({
            "Model": name,
            "CV F1-Macro": f"{cv_mean:.4f} ± {cv_std:.4f}",
            "Test Accuracy": f"{acc:.4f}",
            "Test Macro-F1": f"{macro_f1:.4f}",
            "Test Macro-Precision": f"{macro_prec:.4f}",
            "Test Macro-Recall": f"{macro_rec:.4f}",
            "Best Parameters": str(grid.best_params_)
        })

        eval_details[name] = {
            "cv_f1_macro_mean": float(cv_mean),
            "cv_f1_macro_std": float(cv_std),
            "test_accuracy": float(acc),
            "test_macro_f1": float(macro_f1),
            "test_weighted_f1": float(weighted_f1),
            "test_macro_precision": float(macro_prec),
            "test_macro_recall": float(macro_rec),
            "best_params": grid.best_params_,
            "classification_report": rep_dict,
            "classification_report_str": rep_str
        }

        # Pemilihan model terbaik berdasarkan CV Macro-F1
        if cv_mean > best_cv_score:
            best_cv_score = cv_mean
            best_model_name = name

    df_comp = pd.DataFrame(comparison_rows)
    return df_comp, eval_details, best_model_name


def plot_confusion_matrices(
    fitted_grids: Dict[str, GridSearchCV],
    X_test: np.ndarray,
    y_test: np.ndarray,
    classes: np.ndarray
):
    """
    Membuat dan menyimpan grafik confusion matrix untuk ketiga model ke outputs/confusion_matrix.png.
    """
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    num_models = len(fitted_grids)

    fig, axes = plt.subplots(1, num_models, figsize=(6 * num_models, 5))
    if num_models == 1:
        axes = [axes]

    for ax, (name, grid) in zip(axes, fitted_grids.items()):
        y_pred = grid.best_estimator_.predict(X_test)
        cm = confusion_matrix(y_test, y_pred, labels=classes)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(f"{name}\n(Akurasi: {accuracy_score(y_test, y_pred)*100:.1f}%)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Prediksi Label", fontsize=10)
        ax.set_ylabel("Label Sebenarnya", fontsize=10)
        ax.grid(False)

    plt.tight_layout()
    plt.savefig(config.CONFUSION_MATRIX_PNG, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Confusion Matrix disimpan ke {config.CONFUSION_MATRIX_PNG}")


def plot_feature_importance(rf_grid: GridSearchCV):
    """
    Membuat dan menyimpan grafik Feature Importance Random Forest
    yang dikelompokkan berdasarkan jenis fitur ke outputs/feature_importance.png.
    """
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    rf_model = rf_grid.best_estimator_.named_steps["model"]
    importances = rf_model.feature_importances_

    # Agregasi pentingnya fitur berdasarkan grup
    group_scores = {}
    for group_name, (start_idx, end_idx) in features.FEATURE_GROUPS.items():
        score = np.sum(importances[start_idx:end_idx])
        group_scores[group_name] = float(score)

    sorted_groups = sorted(group_scores.items(), key=lambda x: x[1], reverse=True)
    group_names = [g[0] for g in sorted_groups]
    group_vals = [g[1] * 100 for g in sorted_groups]

    # Ambil juga 10 fitur individual teratas
    feat_names = features.FEATURE_NAMES
    top10_idx = np.argsort(importances)[-10:]
    top10_names = [feat_names[i] for i in top10_idx]
    top10_vals = [importances[i] * 100 for i in top10_idx]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Bar chart grup fitur
    bars1 = ax1.barh(group_names, group_vals, color="#3b82f6", edgecolor="#1d4ed8")
    ax1.set_xlabel("Kontribusi Relatif Total (%)", fontsize=10, fontweight="bold")
    ax1.set_title("Pentingnya Fitur per Kelompok", fontsize=12, fontweight="bold")
    ax1.invert_yaxis()
    for bar in bars1:
        width = bar.get_width()
        ax1.text(width + 0.5, bar.get_y() + bar.get_height() / 2, f"{width:.1f}%",
                 va="center", ha="left", fontsize=9, fontweight="bold")

    # Bar chart 10 fitur individu teratas
    bars2 = ax2.barh(top10_names, top10_vals, color="#10b981", edgecolor="#047857")
    ax2.set_xlabel("Nilai Importance (%)", fontsize=10, fontweight="bold")
    ax2.set_title("Top 10 Fitur Individual Terpenting", fontsize=12, fontweight="bold")
    for bar in bars2:
        width = bar.get_width()
        ax2.text(width + 0.05, bar.get_y() + bar.get_height() / 2, f"{width:.2f}%",
                 va="center", ha="left", fontsize=8)

    plt.tight_layout()
    plt.savefig(config.FEATURE_IMPORTANCE_PNG, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Grafik Feature Importance disimpan ke {config.FEATURE_IMPORTANCE_PNG}")


def save_best_model_and_metadata(
    fitted_grids: Dict[str, GridSearchCV],
    best_model_name: str,
    eval_details: Dict[str, Any],
    classes: np.ndarray,
    training_time: float
):
    """
    Menyimpan model terbaik ke models/best_model.joblib
    dan metadata lengkap ke models/metadata.json.
    """
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    best_pipeline = fitted_grids[best_model_name].best_estimator_
    joblib.dump(best_pipeline, config.BEST_MODEL_PATH)
    print(f"[INFO] Model terbaik ({best_model_name}) disimpan ke {config.BEST_MODEL_PATH}")

    # Ambil urutan kelas pasti dari model
    model_classes = list(best_pipeline.classes_)

    metadata = {
        "selected_model_name": best_model_name,
        "class_names": model_classes,
        "class_colors": {c: config.CLASS_COLORS.get(c, "#64748b") for c in model_classes},
        "sklearn_version": sklearn.__version__,
        "use_5_classes": config.USE_5_CLASSES,
        "training_time_seconds": round(training_time, 2),
        "feature_dim": features.TOTAL_FEATURE_DIM,
        "roi_config": {
            "image_width": config.IMAGE_WIDTH,
            "image_height": config.IMAGE_HEIGHT,
            "top_crop_ratio": config.ROI_TOP_CROP
        },
        "mapping_config": config.MAPPING_3_CLASSES,
        "models_evaluation": eval_details
    }

    with open(config.METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"[INFO] Metadata disimpan ke {config.METADATA_PATH}")


def main():
    total_start_time = time.time()
    print("=" * 70)
    print("PELATIHAN & EVALUASI SISTEM DETEKSI KEMACETAN LALU LINTAS")
    print("Pendekatan: Klasik Machine Learning (KNN, SVM RBF, Random Forest)")
    print("=" * 70)

    # 1. Muat data
    X_train, y_train, X_test, y_test, paths_test, classes = load_dataset()

    # 2. Training & GridSearch
    fitted_grids = train_and_tune_models(X_train, y_train)

    # 3. Evaluasi pada data uji murni (Test set)
    df_comp, eval_details, best_model_name = evaluate_models(fitted_grids, X_test, y_test, classes)

    # Simpan perbandingan CSV
    df_comp.to_csv(config.MODEL_COMPARISON_CSV, index=False)
    print(f"\n[INFO] Tabel perbandingan model disimpan ke {config.MODEL_COMPARISON_CSV}")

    # 4. Buat visualisasi
    plot_confusion_matrices(fitted_grids, X_test, y_test, classes)
    if "Random Forest" in fitted_grids:
        plot_feature_importance(fitted_grids["Random Forest"])

    # 5. Simpan model terbaik dan metadata
    total_time = time.time() - total_start_time
    save_best_model_and_metadata(fitted_grids, best_model_name, eval_details, classes, total_time)

    # 6. Cetak ringkasan terminal
    print("\n" + "=" * 70)
    print("RINGKASAN HASIL EVALUASI MODEL (DATA UJI INDEPENDEN)")
    print("=" * 70)
    print(df_comp.to_string(index=False))
    print("\n" + "-" * 70)
    print(f"MODEL TERBAIK TERPILIH : {best_model_name}")
    print(f"CV F1-Macro Validasi   : {eval_details[best_model_name]['cv_f1_macro_mean']:.4f}")
    print(f"Test Accuracy          : {eval_details[best_model_name]['test_accuracy'] * 100:.2f}%")
    print(f"Test Macro-F1          : {eval_details[best_model_name]['test_macro_f1']:.4f}")
    print(f"Total Waktu Pelatihan  : {total_time:.2f} detik")
    print("=" * 70)

    print("\nLaporan Klasifikasi Lengkap Model Terbaik:")
    print(eval_details[best_model_name]["classification_report_str"])


if __name__ == "__main__":
    main()
