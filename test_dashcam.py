"""
Modul Pengujian Model pada Dataset Dashcam (Tanpa Label)
Menguji generalisasi model terhadap sudut pandang dashcam yang berbeda dari CCTV lalu lintas.
"""
import sys
import json
from pathlib import Path

import joblib
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
import features


def run_dashcam_test():
    print("=" * 65)
    print("PENGUJIAN MODEL PADA DATASET DASHCAM")
    print("=" * 65)

    dashcam_dir = config.DASHCAM_DIR
    if not dashcam_dir.exists():
        print(f"[INFO] Folder dashcam tidak ditemukan di: {dashcam_dir}")
        print("Pengujian dashcam dilewati tanpa error.")
        return

    # Kumpulkan semua file gambar di folder dashcam
    img_paths = [
        p for p in dashcam_dir.iterdir()
        if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTENSIONS
    ]

    if len(img_paths) == 0:
        print(f"[INFO] Folder dashcam {dashcam_dir} kosong (belum ada gambar).")
        print("Pengujian dashcam dilewati tanpa error.")
        return

    # Periksa model terbaik
    if not config.BEST_MODEL_PATH.exists():
        print(f"[PERINGATAN] Model terbaik tidak ditemukan di {config.BEST_MODEL_PATH}")
        print("Silakan jalankan 'python train.py' terlebih dahulu.")
        return

    print(f"[INFO] Memuat model terbaik dari {config.BEST_MODEL_PATH}...")
    model = joblib.load(config.BEST_MODEL_PATH)

    # Muat metadata
    classes = list(model.classes_)
    if config.METADATA_PATH.exists():
        with open(config.METADATA_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
            classes = meta.get("class_names", classes)

    print(f"[INFO] Model siap digunakan. Kelas target: {classes}")
    print(f"[INFO] Ditemukan {len(img_paths)} gambar dashcam untuk diuji.\n")

    results = []
    grid_items = []

    for idx, p in enumerate(img_paths, 1):
        img_bgr = features.read_image_safe(p)
        if img_bgr is None:
            print(f"[{idx}/{len(img_paths)}] Melewati gambar rusak: {p.name}")
            continue

        feat_vec = features.extract_features(img_bgr).reshape(1, -1)
        pred_label = model.predict(feat_vec)[0]
        
        # Probabilitas
        probs = model.predict_proba(feat_vec)[0]
        conf = float(np.max(probs)) * 100.0

        prob_dict = {f"prob_{c}": round(float(probs[i]) * 100, 2) for i, c in enumerate(classes)}

        row = {
            "file_name": p.name,
            "predicted_label": pred_label,
            "confidence_pct": round(conf, 2),
            **prob_dict
        }
        results.append(row)

        print(f"[{idx}/{len(img_paths)}] {p.name:<25} -> {pred_label:<8} ({conf:5.1f}%)")

        # Simpan untuk grid gambar
        grid_items.append((p.name, img_bgr, pred_label, conf))

    # 1. Simpan CSV
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(config.DASHCAM_CSV_PATH, index=False)
    print(f"\n[SUKSES] Hasil pengujian dashcam disimpan ke: {config.DASHCAM_CSV_PATH}")

    # 2. Buat grid contoh prediksi (maksimal 9 gambar)
    if grid_items:
        display_items = grid_items[:9]
        n_samples = len(display_items)
        cols = min(3, n_samples)
        rows = (n_samples + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
        if n_samples == 1:
            axes = np.array([axes])
        axes = np.array(axes).flatten()

        for i, (name, img_bgr, label, conf) in enumerate(display_items):
            ax = axes[i]
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            ax.imshow(img_rgb)
            color = config.CLASS_COLORS.get(label, "#1e293b")
            ax.set_title(
                f"{name}\nPrediksi: {label} ({conf:.1f}%)",
                fontsize=10,
                fontweight="bold",
                color=color,
                bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec=color, lw=1.5)
            )
            ax.axis("off")

        # Nonaktifkan axis kosong jika ada
        for j in range(i + 1, len(axes)):
            axes[j].axis("off")

        plt.suptitle("Pengujian Sudut Pandang Dashcam (Tanpa Label)", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(config.DASHCAM_GRID_PATH, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"[SUKSES] Gambar grid contoh disimpan ke: {config.DASHCAM_GRID_PATH}")

    print("=" * 65)


if __name__ == "__main__":
    run_dashcam_test()
