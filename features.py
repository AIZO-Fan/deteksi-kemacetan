"""
Modul Ekstraksi Fitur untuk Deteksi Kemacetan Lalu Lintas
Menggunakan pendekatan computer vision & machine learning klasik
"""
import sys
import argparse
import time
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Any

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from joblib import Parallel, delayed

import config


def read_image_safe(image_path: Path) -> Optional[np.ndarray]:
    """
    Membaca gambar secara aman menggunakan cv2.imdecode dan np.fromfile
    agar mendukung path dengan spasi atau karakter khusus di Windows/Linux/macOS.
    Mengembalikan None jika gambar rusak atau tidak bisa dibaca.
    """
    try:
        path_str = str(image_path)
        img_array = np.fromfile(path_str, dtype=np.uint8)
        if img_array.size == 0:
            return None
        image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        return image
    except Exception:
        return None


def get_roi(image_bgr: np.ndarray, top_crop_ratio: float = config.ROI_TOP_CROP) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Memotong bagian atas gambar (langit) untuk fokus pada permukaan jalan (ROI).
    Mengembalikan (roi_image, (x, y, w, h)).
    """
    h, w = image_bgr.shape[:2]
    top_y = int(h * top_crop_ratio)
    roi = image_bgr[top_y:h, 0:w]
    bbox = (0, top_y, w, h - top_y)
    return roi, bbox


def get_feature_metadata() -> Tuple[List[str], Dict[str, Tuple[int, int]]]:
    """
    Menghasilkan daftar nama fitur dan rentang indeks grup fitur
    untuk visualisasi Feature Importance.
    """
    names = []
    groups = {}
    current_idx = 0

    # 1. Canny
    start_idx = current_idx
    names.append("canny_total_density")
    for r in range(config.CANNY_GRID_ROWS):
        for c in range(config.CANNY_GRID_COLS):
            names.append(f"canny_grid_{r}_{c}")
    current_idx = len(names)
    groups["Kepadatan Tepi (Canny)"] = (start_idx, current_idx)

    # 2. HSV Color Histogram
    start_idx = current_idx
    for ch in ["H", "S", "V"]:
        for b in range(config.HSV_BINS_PER_CHANNEL):
            names.append(f"hsv_{ch}_bin_{b}")
    current_idx = len(names)
    groups["Histogram Warna (HSV)"] = (start_idx, current_idx)

    # 3. HOG
    start_idx = current_idx
    hog_cells_w = config.HOG_IMAGE_SIZE[0] // config.HOG_PIXELS_PER_CELL[0]
    hog_cells_h = config.HOG_IMAGE_SIZE[1] // config.HOG_PIXELS_PER_CELL[1]
    num_hog_feats = hog_cells_w * hog_cells_h * config.HOG_ORIENTATIONS
    for i in range(num_hog_feats):
        names.append(f"hog_feat_{i}")
    current_idx = len(names)
    groups["Bentuk Kendaraan (HOG)"] = (start_idx, current_idx)

    # 4. LBP Texture
    start_idx = current_idx
    n_lbp_bins = config.LBP_N_POINTS + 2  # Uniform LBP
    for i in range(n_lbp_bins):
        names.append(f"lbp_bin_{i}")
    current_idx = len(names)
    groups["Tekstur Permukaan (LBP)"] = (start_idx, current_idx)

    # 5. Brightness & Dark Pixels
    start_idx = current_idx
    names.append("brightness_mean")
    names.append("brightness_std")
    names.append("dark_pixel_ratio")
    current_idx = len(names)
    groups["Kecerahan & Kontras"] = (start_idx, current_idx)

    return names, groups


FEATURE_NAMES, FEATURE_GROUPS = get_feature_metadata()
TOTAL_FEATURE_DIM = len(FEATURE_NAMES)


def extract_features(image_bgr: np.ndarray) -> np.ndarray:
    """
    Ekstraksi fitur gabungan dari gambar BGR.
    Fungsi ini DIPAKAI BERSAMA oleh proses training, pengujian dashcam, dan web app.
    
    Langkah:
    1. Resize ke ukuran standar (320x240)
    2. Potong ROI jalan (buang 35% bagian atas langit)
    3. Hitung fitur pada ROI:
       - Canny edge density (total + grid 3x3)
       - HSV color histogram (8 bin per kanal)
       - HOG global pada grayscale kecil (128x64)
       - LBP uniform histogram (tekstur)
       - Kecerahan (mean, std) dan rasio piksel gelap
    4. Mengembalikan vektor numpy float32 1-dimensi
    """
    # 1. Resize standar
    resized = cv2.resize(image_bgr, (config.IMAGE_WIDTH, config.IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)

    # 2. Potong ROI (35% atas dibuang)
    roi_bgr, _ = get_roi(resized, config.ROI_TOP_CROP)
    roi_h, roi_w = roi_bgr.shape[:2]
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    features = []

    # 3a. Canny Edge Density
    edges = cv2.Canny(roi_gray, config.CANNY_LOW_THRESHOLD, config.CANNY_HIGH_THRESHOLD)
    total_density = np.count_nonzero(edges) / float(roi_h * roi_w)
    features.append(total_density)

    # 3x3 Grid Canny
    cell_h = roi_h // config.CANNY_GRID_ROWS
    cell_w = roi_w // config.CANNY_GRID_COLS
    for r in range(config.CANNY_GRID_ROWS):
        r_start = r * cell_h
        r_end = (r + 1) * cell_h if r < config.CANNY_GRID_ROWS - 1 else roi_h
        for c in range(config.CANNY_GRID_COLS):
            c_start = c * cell_w
            c_end = (c + 1) * cell_w if c < config.CANNY_GRID_COLS - 1 else roi_w
            cell = edges[r_start:r_end, c_start:c_end]
            cell_density = np.count_nonzero(cell) / float(cell.size) if cell.size > 0 else 0.0
            features.append(cell_density)

    # 3b. Histogram Warna HSV (8 bin per kanal, dinormalisasi)
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    for ch, max_val in [(0, 180), (1, 256), (2, 256)]:
        hist = cv2.calcHist([roi_hsv], [ch], None, [config.HSV_BINS_PER_CHANNEL], [0, max_val])
        hist_sum = hist.sum()
        if hist_sum > 0:
            hist = hist / hist_sum
        features.extend(hist.flatten().tolist())

    # 3c. HOG Global pada Grayscale Kecil (128x64)
    roi_hog_img = cv2.resize(roi_gray, config.HOG_IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    hog_vec = hog(
        roi_hog_img,
        orientations=config.HOG_ORIENTATIONS,
        pixels_per_cell=config.HOG_PIXELS_PER_CELL,
        cells_per_block=config.HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        visualize=False
    )
    features.extend(hog_vec.tolist())

    # 3d. LBP Texture Histogram (Uniform)
    lbp = local_binary_pattern(
        roi_gray,
        P=config.LBP_N_POINTS,
        R=config.LBP_RADIUS,
        method=config.LBP_METHOD
    )
    n_lbp_bins = config.LBP_N_POINTS + 2
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_lbp_bins + 1), density=False)
    lbp_sum = lbp_hist.sum()
    if lbp_sum > 0:
        lbp_hist = lbp_hist.astype(np.float32) / float(lbp_sum)
    features.extend(lbp_hist.tolist())

    # 3e. Kecerahan (Mean, Std) & Rasio Piksel Gelap
    mean_val = float(np.mean(roi_gray)) / 255.0
    std_val = float(np.std(roi_gray)) / 255.0
    dark_pixels = np.count_nonzero(roi_gray < config.DARK_PIXEL_THRESHOLD)
    dark_ratio = float(dark_pixels) / float(roi_gray.size) if roi_gray.size > 0 else 0.0

    features.append(mean_val)
    features.append(std_val)
    features.append(dark_ratio)

    return np.array(features, dtype=np.float32)


def normalize_class_name(folder_name: str) -> Optional[str]:
    """
    Menormalkan nama folder kelas (mengabaikan huruf besar/kecil, spasi, tanda hubung, garis bawah)
    ke nama kanonikal 5 kelas.
    """
    cleaned = folder_name.lower().replace(" ", "").replace("_", "").replace("-", "")
    return config.CANONICAL_5_CLASSES.get(cleaned, None)


def scan_dataset(root_dir: Path) -> List[Dict[str, Any]]:
    """
    Menelusuri direktori dataset secara rekursif dan mendeteksi:
    - Split (train / val / test)
    - Kelas asli (5 kelas)
    - Target kelas (3 kelas atau 5 kelas tergantung config.USE_5_CLASSES)
    - File path
    """
    samples = []
    root_dir = Path(root_dir).resolve()

    if not root_dir.exists():
        print(f"[PERINGATAN] Direktori dataset tidak ditemukan: {root_dir}")
        return samples

    # Deteksi apakah ada subfolder train/validation/test
    all_files = [p for p in root_dir.rglob("*") if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTENSIONS]

    unknown_classes = set()

    for p in all_files:
        # Tentukan split berdasarkan nama folder leluhur
        parts = [part.lower() for part in p.parent.parts]
        
        split = "train"
        if any("val" in part for part in parts):
            split = "val"
        elif any("test" in part for part in parts):
            split = "test"
        elif any("train" in part for part in parts):
            split = "train"

        # Tentukan nama kelas dari folder langsung tempat file berada
        raw_class_name = p.parent.name
        canonical_class = normalize_class_name(raw_class_name)

        if canonical_class is None:
            # Coba cari di salah satu folder leluhur di bawah root
            rel_parts = p.relative_to(root_dir).parts[:-1]
            for part in rel_parts:
                candidate = normalize_class_name(part)
                if candidate:
                    canonical_class = candidate
                    break

        if canonical_class is None:
            unknown_classes.add(raw_class_name)
            continue

        # Mapping ke 3 kelas atau gunakan 5 kelas
        if config.USE_5_CLASSES:
            final_class = canonical_class
        else:
            final_class = config.MAPPING_3_CLASSES[canonical_class]

        samples.append({
            "path": str(p),
            "split": split,
            "raw_class": raw_class_name,
            "canonical_5_class": canonical_class,
            "final_class": final_class
        })

    if unknown_classes:
        print(f"[PERINGATAN] Ditemukan nama kelas yang tidak dikenal dalam dataset: {unknown_classes}")
        print("Pastikan untuk memeriksa mapping di config.py.")

    return samples


def _process_single_image(sample: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Fungsi helper untuk ekstraksi paralel per gambar"""
    p = Path(sample["path"])
    img = read_image_safe(p)
    if img is None:
        return None
    feats = extract_features(img)
    return {
        "features": feats,
        "split": sample["split"],
        "final_class": sample["final_class"],
        "canonical_5_class": sample["canonical_5_class"],
        "path": sample["path"]
    }


def extract_and_save_dataset(force: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Mengekstrak fitur dari seluruh dataset secara paralel dan menyimpannya ke outputs/features.npz.
    Jika file sudah ada dan tidak diforce, muat dari file cache.
    """
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = config.FEATURES_PATH

    if cache_path.exists() and not force:
        print(f"[INFO] Memuat fitur yang tersimpan dari {cache_path}...")
        data = np.load(cache_path, allow_pickle=True)
        # Cek apakah konfigurasi USE_5_CLASSES sesuai
        cached_5_classes = bool(data.get("use_5_classes", False))
        if cached_5_classes == config.USE_5_CLASSES:
            print("[INFO] Fitur cache valid dan siap digunakan.")
            return data["X"], data["y"], data["split"], data["paths"]
        else:
            print("[INFO] Konfigurasi USE_5_CLASSES berbeda dengan cache, melakukan ekstraksi ulang...")

    print("=" * 60)
    print("MEMULAI EKSTRAKSI FITUR DATASET")
    print(f"Target Kelas: {'5 Kelas' if config.USE_5_CLASSES else '3 Kelas (Lancar, Ramai, Padat)'}")
    print("=" * 60)

    samples = scan_dataset(config.TRAFFIC_DIR)
    total_found = len(samples)
    print(f"Total file gambar terdeteksi: {total_found}")

    if total_found == 0:
        raise RuntimeError(f"Tidak ada gambar yang ditemukan di {config.TRAFFIC_DIR}")

    # Laporkan distribusi kelas
    raw_counts = {}
    final_counts = {}
    split_counts = {}

    for s in samples:
        c5 = s["canonical_5_class"]
        cf = s["final_class"]
        sp = s["split"]
        raw_counts[c5] = raw_counts.get(c5, 0) + 1
        final_counts[cf] = final_counts.get(cf, 0) + 1
        split_counts[sp] = split_counts.get(sp, 0) + 1

    print("\n--- DISTRIBUSI KELAS ASLI (5 KELAS) ---")
    for k, v in sorted(raw_counts.items()):
        print(f"  {k:15s}: {v:5d} gambar ({v / total_found * 100:.1f}%)")

    print(f"\n--- DISTRIBUSI KELAS AKHIR ({'5 KELAS' if config.USE_5_CLASSES else '3 KELAS'}) ---")
    for k, v in sorted(final_counts.items()):
        print(f"  {k:15s}: {v:5d} gambar ({v / total_found * 100:.1f}%)")

    print("\n--- DISTRIBUSI SPLIT DATA ---")
    for k, v in sorted(split_counts.items()):
        print(f"  {k:15s}: {v:5d} gambar")

    start_time = time.time()
    print(f"\nMengekstrak fitur menggunakan {TOTAL_FEATURE_DIM} dimensi fitur secara paralel...")

    # Ekstraksi paralel menggunakan joblib
    results = Parallel(n_jobs=-1, batch_size=32, verbose=5)(
        delayed(_process_single_image)(s) for s in samples
    )

    valid_results = [r for r in results if r is not None]
    corrupted_count = total_found - len(valid_results)
    if corrupted_count > 0:
        print(f"[PERINGATAN] Melewati {corrupted_count} gambar rusak/tidak terbaca.")
    else:
        print("[INFO] Semua gambar berhasil dibaca tanpa kerusakan.")

    X = np.array([r["features"] for r in valid_results], dtype=np.float32)
    y = np.array([r["final_class"] for r in valid_results], dtype=object)
    splits = np.array([r["split"] for r in valid_results], dtype=object)
    paths = np.array([r["path"] for r in valid_results], dtype=object)

    # Simpan ke file .npz
    np.savez_compressed(
        cache_path,
        X=X,
        y=y,
        split=splits,
        paths=paths,
        feature_names=np.array(FEATURE_NAMES),
        use_5_classes=config.USE_5_CLASSES
    )

    elapsed = time.time() - start_time
    print(f"\n[SUKSES] Ekstraksi {len(X)} sampel selesai dalam {elapsed:.2f} detik.")
    print(f"Ukuran matriks X: {X.shape}, Dimensi fitur: {X.shape[1]}")
    print(f"Disimpan di: {cache_path}\n")

    return X, y, splits, paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ekstraksi Fitur Dataset Lalu Lintas")
    parser.add_argument("--force", action="store_true", help="Paksa ekstraksi ulang meskipun cache ada")
    args = parser.parse_args()

    extract_and_save_dataset(force=args.force)
