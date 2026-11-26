"""
Web Application Flask - Sistem Deteksi Kemacetan Lalu Lintas
Berjalan mandiri (offline) tanpa dependensi CDN eksternal
"""
import io
import json
import base64
from pathlib import Path
from typing import Optional, Dict, Any

import cv2
import numpy as np
import joblib
from flask import Flask, render_template, request, jsonify, send_from_directory

import config
import features

app = Flask(
    __name__,
    template_folder=str(config.TEMPLATES_DIR),
    static_folder=str(config.STATIC_DIR)
)

# Batas ukuran payload: 10 MB
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Variabel global untuk model dan metadata
MODEL = None
METADATA = None
CLASSES = []


def load_model_and_metadata():
    """
    Memuat model terbaik dan metadata sekali saat startup server.
    Jika belum ada file model, server tetap berjalan tanpa crash.
    """
    global MODEL, METADATA, CLASSES

    if not config.BEST_MODEL_PATH.exists():
        print("=" * 60)
        print("[PERINGATAN] File model 'models/best_model.joblib' belum ditemukan!")
        print("Silakan jalankan 'python train.py' terlebih dahulu untuk melatih model.")
        print("Web server tetap berjalan dalam mode siaga.")
        print("=" * 60)
        return

    try:
        MODEL = joblib.load(config.BEST_MODEL_PATH)
        print(f"[INFO] Berhasil memuat model: {config.BEST_MODEL_PATH}")
        CLASSES = list(MODEL.classes_)

        if config.METADATA_PATH.exists():
            with open(config.METADATA_PATH, "r", encoding="utf-8") as f:
                METADATA = json.load(f)
                CLASSES = METADATA.get("class_names", CLASSES)
            print(f"[INFO] Berhasil memuat metadata model: {METADATA.get('selected_model_name')}")
        print(f"[INFO] Urutan kelas model: {CLASSES}")
    except Exception as e:
        print(f"[ERROR] Gagal memuat model: {e}")
        MODEL = None
        METADATA = None


# Muat model saat inisialisasi modul
load_model_and_metadata()


def draw_roi_and_prediction(image_bgr: np.ndarray, label: str, confidence: float) -> str:
    """
    Menggambar kotak Region of Interest (ROI) dan label prediksi pada gambar,
    lalu mengonversinya menjadi string Data URL base64 JPEG untuk ditampilkan langsung di browser.
    """
    vis = image_bgr.copy()
    h, w = vis.shape[:2]
    top_y = int(h * config.ROI_TOP_CROP)

    # 1. Overlay area yang diabaikan (langit) dengan transparansi
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, top_y), (40, 40, 40), -1)
    cv2.addWeighted(overlay, 0.45, vis, 0.55, 0, vis)

    # 2. Garis batas ROI jalan
    color_hex = config.CLASS_COLORS.get(label, "#10b981").lstrip("#")
    # Konversi hex ke BGR
    b = int(color_hex[4:6], 16)
    g = int(color_hex[2:4], 16)
    r = int(color_hex[0:2], 16)
    box_color = (b, g, r)

    cv2.line(vis, (0, top_y), (w, top_y), box_color, 2, cv2.LINE_AA)
    cv2.rectangle(vis, (0, top_y), (w, h), box_color, 2, cv2.LINE_AA)

    # 3. Label teks di sudut ROI
    tag_text = f"ROI ANALISIS: {label.upper()} ({confidence:.1f}%)"
    cv2.putText(vis, tag_text, (10, max(24, top_y + 25)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(vis, tag_text, (10, max(24, top_y + 25)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)

    # Encode ke JPEG base64
    success, buffer = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not success:
        return ""
    b64_str = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/jpeg;base64,{b64_str}"


@app.route("/")
def index():
    """Halaman utama sistem deteksi kemacetan lalu lintas"""
    model_ready = MODEL is not None
    selected_model_name = METADATA.get("selected_model_name", "Belum Tersedia") if METADATA else "Belum Tersedia"
    return render_template(
        "index.html",
        model_ready=model_ready,
        model_name=selected_model_name,
        class_colors=config.CLASS_COLORS
    )


@app.route("/predict", methods=["POST"])
def predict():
    """
    Endpoint inferensi gambar:
    Menerima file gambar (multipart form-data), mengekstrak fitur,
    memprediksi tingkat kemacetan, dan mengembalikan JSON lengkap.
    """
    global MODEL, METADATA, CLASSES

    # Cek ketersediaan model
    if MODEL is None:
        # Coba muat ulang jika barusan dilatih
        load_model_and_metadata()
        if MODEL is None:
            return jsonify({
                "success": False,
                "error": "Model Machine Learning belum dilatih. Silakan jalankan 'python train.py' di terminal terlebih dahulu."
            }), 503

    # Validasi file dalam request
    if "image" not in request.files:
        return jsonify({
            "success": False,
            "error": "Permintaan tidak valid: File gambar tidak ditemukan dalam form (field 'image')."
        }), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({
            "success": False,
            "error": "Nama file kosong. Silakan pilih gambar yang valid."
        }), 400

    # Validasi ekstensi
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in config.SUPPORTED_EXTENSIONS and file_ext != ".blob":
        return jsonify({
            "success": False,
            "error": f"Format file '{file_ext}' tidak didukung. Gunakan format JPG, JPEG, PNG, atau BMP."
        }), 400

    try:
        # Baca gambar dari memory stream
        file_bytes = file.read()
        if len(file_bytes) == 0:
            return jsonify({"success": False, "error": "File gambar kosong atau korup."}), 400

        nparr = np.frombuffer(file_bytes, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img_bgr is None:
            return jsonify({
                "success": False,
                "error": "Gagal mendekode gambar. Pastikan file adalah gambar valid dan tidak rusak."
            }), 400

        # Ekstraksi fitur yang identik dengan proses training
        features_vec = features.extract_features(img_bgr).reshape(1, -1)

        # Prediksi label dan probabilitas
        pred_label = MODEL.predict(features_vec)[0]
        probs = MODEL.predict_proba(features_vec)[0]

        # Ambil probabilitas per kelas sesuai urutan classes_ model
        prob_dict = {}
        for idx, cls_name in enumerate(CLASSES):
            prob_dict[cls_name] = round(float(probs[idx]) * 100.0, 2)

        conf = float(np.max(probs)) * 100.0
        color = config.CLASS_COLORS.get(pred_label, "#10b981")

        # Buat gambar visualisasi dengan ROI dan label
        annotated_b64 = draw_roi_and_prediction(img_bgr, pred_label, conf)

        h, w = img_bgr.shape[:2]
        top_y = int(h * config.ROI_TOP_CROP)

        return jsonify({
            "success": True,
            "label": pred_label,
            "confidence": round(conf, 2),
            "probabilities": prob_dict,
            "color": color,
            "roi_box": {
                "x": 0,
                "y": top_y,
                "width": w,
                "height": h - top_y,
                "crop_ratio": config.ROI_TOP_CROP
            },
            "annotated_image": annotated_b64
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Terjadi kesalahan saat memproses gambar: {str(e)}"
        }), 500


@app.route("/api/model-info", methods=["GET"])
def model_info():
    """
    Endpoint informasi model, metrik evaluasi, dan konfigurasi sistem.
    """
    global METADATA

    if METADATA is None:
        if config.METADATA_PATH.exists():
            with open(config.METADATA_PATH, "r", encoding="utf-8") as f:
                METADATA = json.load(f)

    if METADATA is None:
        return jsonify({
            "success": False,
            "message": "Metadata model belum tersedia. Jalankan 'python train.py'."
        }), 404

    # Cek ketersediaan tabel perbandingan CSV
    comparison_table = []
    if config.MODEL_COMPARISON_CSV.exists():
        import pandas as pd
        df = pd.read_csv(config.MODEL_COMPARISON_CSV)
        comparison_table = df.to_dict(orient="records")

    return jsonify({
        "success": True,
        "metadata": METADATA,
        "comparison_table": comparison_table
    })


@app.route("/outputs/<path:filename>")
def serve_output(filename: str):
    """
    Melayani file grafik evaluasi (confusion matrix, feature importance, dll)
    dari direktori outputs/.
    """
    return send_from_directory(str(config.OUTPUTS_DIR), filename)


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("SISTEM DETEKSI KEMACETAN LALU LINTAS BERJALAN")
    print("Akses web browser di: http://127.0.0.1:5000")
    print("=" * 60 + "\n")
    app.run(host="127.0.0.1", port=5000, debug=False)
