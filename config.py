"""
Konfigurasi Sistem Deteksi Kemacetan Lalu Lintas
Menggunakan Pendekatan Machine Learning Klasik
"""
from pathlib import Path

# Direktori Dasar
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRAFFIC_DIR = DATA_DIR / "traffic-density"
DASHCAM_DIR = DATA_DIR / "dashcam"

MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

# Path File Penting
FEATURES_PATH = OUTPUTS_DIR / "features.npz"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"
DASHCAM_CSV_PATH = OUTPUTS_DIR / "dashcam_results.csv"
DASHCAM_GRID_PATH = OUTPUTS_DIR / "dashcam_grid.png"
MODEL_COMPARISON_CSV = OUTPUTS_DIR / "model_comparison.csv"
CONFUSION_MATRIX_PNG = OUTPUTS_DIR / "confusion_matrix.png"
FEATURE_IMPORTANCE_PNG = OUTPUTS_DIR / "feature_importance.png"

# Konfigurasi Dataset & Mapping Kelas
USE_5_CLASSES = False

# Mapping nama folder ke nama kanonikal 5 kelas
CANONICAL_5_CLASSES = {
    "empty": "Empty",
    "low": "Low",
    "medium": "Medium",
    "high": "High",
    "trafficjam": "Traffic Jam",
    "traffic_jam": "Traffic Jam",
    "traffic-jam": "Traffic Jam"
}

# Mapping 5 kelas ke 3 kelas (Lancar, Ramai, Padat)
MAPPING_3_CLASSES = {
    "Empty": "Lancar",
    "Low": "Lancar",
    "Medium": "Ramai",
    "High": "Padat",
    "Traffic Jam": "Padat"
}

# Urutan kelas target
CLASSES_3 = ["Lancar", "Ramai", "Padat"]
CLASSES_5 = ["Empty", "Low", "Medium", "High", "Traffic Jam"]

# Warna UI untuk masing-masing kelas
CLASS_COLORS = {
    "Lancar": "#10b981",  # Hijau
    "Ramai": "#f59e0b",   # Kuning/Orange
    "Padat": "#ef4444",   # Merah
    "Empty": "#10b981",
    "Low": "#34d399",
    "Medium": "#f59e0b",
    "High": "#f97316",
    "Traffic Jam": "#ef4444"
}

# Parameter Preprocessing Gambar
IMAGE_WIDTH = 320
IMAGE_HEIGHT = 240
ROI_TOP_CROP = 0.35  # Memotong 35% bagian atas (area langit)

# Parameter Ekstraksi Fitur
CANNY_LOW_THRESHOLD = 50
CANNY_HIGH_THRESHOLD = 150
CANNY_GRID_ROWS = 3
CANNY_GRID_COLS = 3

HSV_BINS_PER_CHANNEL = 8  # 8 x 3 = 24 fitur histogram HSV

HOG_IMAGE_SIZE = (128, 64)  # (width, height) untuk ekstraksi HOG cepat
HOG_ORIENTATIONS = 8
HOG_PIXELS_PER_CELL = (16, 16)
HOG_CELLS_PER_BLOCK = (1, 1)

LBP_RADIUS = 1
LBP_N_POINTS = 8
LBP_METHOD = "uniform"  # n_points + 2 = 10 bin

DARK_PIXEL_THRESHOLD = 40  # Nilai piksel di bawah ini dihitung sebagai piksel gelap

RANDOM_STATE = 42
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
