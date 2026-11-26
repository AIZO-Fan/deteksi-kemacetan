# Sistem Deteksi Kemacetan Lalu Lintas (Traffic Congestion Detection System)

Proyek Tugas Kuliah **Machine Learning** yang mengimplementasikan klasifikasi tingkat kemacetan lalu lintas secara *end-to-end* menggunakan pendekatan **Computer Vision dan Machine Learning Klasik** (tanpa deep learning / neural networks).

Dilengkapi dengan antarmuka web interaktif berbasis **Flask + HTML/CSS/JavaScript murni** yang dapat berjalan **100% offline** tanpa framework frontend maupun dependensi CDN eksternal.

---

## Daftar Isi
1. [Fitur Utama Sistem](#fitur-utama-sistem)
2. [Arsitektur & Rekayasa Fitur Klasik](#arsitektur--rekayasa-fitur-klasik)
3. [Dataset & Mapping Kelas](#dataset--mapping-kelas)
4. [Hasil Pelatihan & Evaluasi Model](#hasil-pelatihan--evaluasi-model)
5. [Instalasi & Persyaratan Sistem](#instalasi--persyaratan-sistem)
6. [Panduan Menjalankan Sistem](#panduan-menjalankan-sistem)
7. [Panduan Demo Kamera Live (Webcam)](#panduan-demo-kamera-live-webcam)
8. [Pengujian Dataset Dashcam](#pengujian-dataset-dashcam)
9. [Keterbatasan Model](#keterbatasan-model)
10. [Ide Pengembangan Lanjutan](#ide-pengembangan-lanjutan)

---

## 1. Fitur Utama Sistem
- **Murni Machine Learning Klasik**: Menggunakan Scikit-Learn, OpenCV, NumPy, Scikit-Image, dan Joblib. Bebas dari ketergantungan library deep learning (tanpa PyTorch, TensorFlow, Keras, atau YOLO).
- **Ekstraksi Fitur Terstandarisasi (`features.py`)**: Fungsi tunggal `extract_features(image_bgr)` dipakai bersama secara identik oleh tahap pelatihan, pengujian dashcam, dan inferensi web.
- **Pencegahan Kebocoran Data (Data Leakage)**: Seluruh pemrosesan skala fitur menggunakan `sklearn.pipeline.Pipeline` bersama `StandardScaler`.
- **Web App Responsif & Modern**:
  - **Tab 1 - Upload Gambar**: Drag-and-drop gambar, pratinjau instan, deteksi tingkat kepadatan, visualisasi kotak Region of Interest (ROI), dan persentase probabilitas tiap kelas.
  - **Tab 2 - Kamera Live**: Streaming webcam via `navigator.mediaDevices.getUserMedia`, inferensi frame otomatis tiap 1,5 detik, voting smoothing 5 frame terakhir untuk stabilitas hasil, dan grafik canvas riwayat keyakinan tanpa library eksternal.
  - **Tab 3 - Tentang Model**: Menampilkan perbandingan performa 3 algoritma (KNN, SVM RBF, Random Forest), visualisasi Confusion Matrix, dan grafik Feature Importance per kelompok fitur.
- **Kompatibel Lintas Platform**: Menggunakan `pathlib.Path` dan pemuatan gambar berbasis buffer biner (`cv2.imdecode(np.fromfile(...))`) yang aman untuk spasi dan karakter khusus di Windows, macOS, dan Linux.

---

## 2. Arsitektur & Rekayasa Fitur Klasik

Sistem mengekstrak vektor fitur berukuran tetap (**303 dimensi**) dari setiap citra:

```
Citra Masukan (BGR)
       │
       ▼
Resize ke 320 x 240
       │
       ▼
Pemotongan ROI Jalan (Membuang 35% Bagian Atas / Area Langit)
       │
       ├─────────────────┬──────────────────┬─────────────────┬──────────────────┬─────────────────┐
       ▼                 ▼                  ▼                 ▼                  ▼                 ▼
 Kepadatan Tepi   Histogram Warna     Bentuk Kendaraan Tekstur Permukaan   Kecerahan Rata-rata  Piksel Gelap
  (Canny 3x3)          (HSV)               (HOG)         (LBP Uniform)          & Deviasi          Rasio
   (10 fitur)        (24 fitur)         (256 fitur)       (10 fitur)            (2 fitur)        (1 fitur)
       │                 │                  │                 │                  │                 │
       └─────────────────┴──────────────────┴─────────────────┴──────────────────┴─────────────────┘
                                           │
                                           ▼
                       Vektor Gabungan 303 Dimensi (float32)
                                           │
                                           ▼
                      Pipeline (StandardScaler + Model Klasifikasi)
                                           │
                                           ▼
                      Prediksi Kelas: Lancar / Ramai / Padat
```

### Rincian Kelompok Fitur:
1. **Region of Interest (ROI)**: Memotong 35% bagian atas gambar (`ROI_TOP_CROP = 0.35`) untuk membuang langit, gedung, dan pepohonan jauh sehingga model hanya berfokus pada dinamika jalan raya.
2. **Kepadatan Tepi (Canny Edge Density - 10 fitur)**:
   - 1 fitur densitas tepi total pada ROI.
   - 9 fitur densitas tepi pada grid spasial 3x3 untuk memetakan konsentrasi kendaraan di lajur kiri, tengah, dan kanan.
3. **Histogram Warna HSV (24 fitur)**:
   - 8 bin per kanal untuk kanal Hue (0–180), Saturation (0–256), dan Value (0–256), masing-masing dinormalisasi. Membedakan warna aspal kosong dengan keberagaman warna kendaraan.
4. **Histogram of Oriented Gradients (HOG - 256 fitur)**:
   - Dihitung pada citra grayscale ROI yang diperkecil ke 128x64 dengan parameter `orientations=8`, `pixels_per_cell=(16, 16)`, dan `cells_per_block=(1, 1)`. Sangat efektif menangkap kontur bodi kendaraan dan garis marka jalan secara efisien.
5. **Tekstur Permukaan Jalan (Local Binary Patterns / LBP Uniform - 10 fitur)**:
   - Menggunakan $P=8, R=1$, menghasilkan 10 bin histogram invarian rotasi untuk mengukur kehalusan permukaan aspal (kondisi lancar) vs ketidakteraturan visual (kondisi macet).
6. **Kecerahan & Rasio Piksel Gelap (3 fitur)**:
   - Rata-rata kecerahan, deviasi standar kecerahan, dan rasio piksel dengan intensitas di bawah threshold 40 untuk mengantisipasi bayangan kendaraan dan variasi pencahayaan.

---

## 3. Dataset & Mapping Kelas

Dataset utama yang digunakan adalah **Traffic Density Singapore** (dari Kaggle) yang telah tersedia secara lokal pada `data/traffic-density/`.

### Struktur Dataset
Dataset memiliki split bawaan yang dihormati sepenuhnya:
- **Data Latih (Train)**: 3.378 gambar
- **Data Validasi (Val)**: 340 gambar
- **Data Uji (Test)**: 320 gambar (seimbang, 64 gambar per kelas)
- **Total Gambar**: 4.038 gambar

### Skema Mapping Kelas
Dataset asli memiliki 5 kelas: `Empty`, `Low`, `Medium`, `High`, dan `Traffic Jam`. Untuk kebutuhan praktis dan keandalan sistem deteksi kemacetan, kelas digabungkan menjadi 3 tingkatan (tersedia opsi `USE_5_CLASSES = False` di `config.py`):

| Kelas Asli (5 Kelas) | Kelas Target (3 Kelas) | Deskripsi Kondisi Jalan |
|---|---|---|
| **Empty** | **Lancar** | Jalan raya kosong, tidak ada antrean kendaraan |
| **Low** | **Lancar** | Lalu lintas sepi, kendaraan melaju lancar |
| **Medium** | **Ramai** | Arus kendaraan padat merayap, volume sedang |
| **High** | **Padat** | Kepadatan tinggi, antrean kendaraan panjang |
| **Traffic Jam** | **Padat** | Kemacetan total, kendaraan berhenti atau sangat lambat |

### Distribusi Kelas:
- **Lancar**: 2.464 gambar (61.0%)
- **Ramai**: 822 gambar (20.4%)
- **Padat**: 752 gambar (18.6%)

> **Catatan Ketidakseimbangan**: Karena jumlah gambar kelas Lancar lebih dominan dibanding Ramai dan Padat, model SVM dan Random Forest dilatih dengan parameter `class_weight='balanced'` untuk mencegah bias mayoritas, serta menggunakan **Macro-F1** sebagai metrik evaluasi utama.

---

## 4. Hasil Pelatihan & Evaluasi Model

Pelatihan dilakukan pada data Train + Val (total 3.718 sampel) menggunakan **GridSearchCV** dengan **5-Fold Cross-Validation** berbobot `scoring='f1_macro'`. Evaluasi akhir dilakukan secara independen **HANYA pada data uji (Test set: 320 sampel)** yang belum pernah dilihat model saat pelatihan.

### Tabel Perbandingan Model (Data Uji Independen)

| Model Algoritma | 5-Fold CV F1-Macro | Test Accuracy | Test Macro-F1 | Test Precision | Test Recall | Hyperparameter Terbaik |
|---|---|---|---|---|---|---|
| **K-Nearest Neighbors (KNN)** | 0.7445 ± 0.0317 | 83.13% | 0.7880 | 0.7958 | 0.7839 | `n_neighbors=7, weights='distance'` |
| **Support Vector Machine (SVM RBF)** | 0.7591 ± 0.0267 | 83.44% | 0.8004 | 0.8021 | 0.7995 | `C=10.0, gamma='scale', class_weight='balanced'` |
| **Random Forest (Terpilih)** | **0.7592 ± 0.0465** | **83.75%** | **0.8133** | **0.8105** | **0.8203** | `n_estimators=200, max_depth=25, class_weight='balanced'` |

### Laporan Klasifikasi Model Terbaik (Random Forest):
```
              precision    recall  f1-score   support

      Lancar       0.87      0.85      0.86       128
       Padat       0.94      0.88      0.91       128
       Ramai       0.62      0.73      0.67        64

    accuracy                           0.84       320
   macro avg       0.81      0.82      0.81       320
weighted avg       0.85      0.84      0.84       320
```

- **Waktu Pelatihan Total**: ~322 detik (~5,3 menit) untuk keseluruhan tuning 3 model di 16 core CPU.
- **Model Terpilih**: **Random Forest** (berdasarkan Macro-F1 validasi cross-validation tertinggi: 0.7592). Model disimpan ke `models/best_model.joblib`.
- **Artefak Evaluasi**:
  - `outputs/confusion_matrix.png`: Matriks kebingungan ketiga model.
  - `outputs/feature_importance.png`: Visualisasi kontribusi kelompok fitur. Kelompok fitur **HOG (Bentuk Kendaraan)** dan **Kepadatan Tepi (Canny)** memberikan kontribusi terbesar dalam membedakan jalan kosong dan jalan macet.
  - `outputs/model_comparison.csv`: Rekap metrik tabular.

---

## 5. Instalasi & Persyaratan Sistem

### Persyaratan Lingkungan:
- Python 3.10 atau versi lebih baru (terverifikasi penuh di Python 3.14)
- Sistem Operasi: Windows 10/11, macOS, atau Linux

### Instalasi Dependensi:
Buka terminal pada direktori proyek dan jalankan:
```bash
pip install -r requirements.txt
```

Isi dari `requirements.txt`:
- `numpy==2.5.5`
- `scikit-learn==1.9.1`
- `opencv-python==5.1.0.95`
- `scikit-image==0.26.0`
- `joblib==1.6.0`
- `matplotlib==3.11.2`
- `pandas==3.1.1`
- `Flask==3.1.2`
- `scipy==1.18.1`
- `Pillow==13.0.0`

---

## 6. Panduan Menjalankan Sistem

Lakukan langkah-langkah berikut secara berurutan:

### Langkah 1: Ekstraksi Fitur & Pelatihan Model
Jalankan skrip pelatihan:
```bash
python train.py
```
*Catatan*: Jika file `outputs/features.npz` belum ada, skrip akan secara otomatis menjalankan ekstraksi fitur paralel dari dataset. Model terbaik akan disimpan di `models/best_model.joblib` bersama `models/metadata.json`.

Jika ingin mengekstrak ulang fitur dari nol:
```bash
python features.py --force
python train.py
```

### Langkah 2: Pengujian Tambahan Dashcam (Opsional)
Jalankan pengujian model pada dataset gambar dashcam:
```bash
python test_dashcam.py
```
Hasil prediksi disimpan di `outputs/dashcam_results.csv` dan `outputs/dashcam_grid.png`.

### Langkah 3: Menjalankan Server Web Flask
Jalankan server aplikasi web:
```bash
python app.py
```

Buka peramban (browser) dan akses:
```
http://127.0.0.1:5000
```

---

## 7. Panduan Demo Kamera Live (Webcam)

Fitur kamera live menggunakan API standar peramban `navigator.mediaDevices.getUserMedia`:
1. Buka tab **Kamera Live** pada antarmuka web `http://127.0.0.1:5000`.
2. Jika diminta oleh peramban, berikan izin (*Allow*) akses kamera.
3. Pilih perangkat kamera dari menu dropdown, lalu klik tombol **Mulai Kamera**.
4. **Cara Demo**:
   - Jika Anda berada di dalam ruangan, arahkan webcam laptop/PC Anda ke layar monitor sekunder atau layar ponsel yang sedang memutar video CCTV lalu lintas (misalnya cari "Traffic Camera Singapore Live" atau "Jakarta Traffic Live" di YouTube).
   - Sistem akan menangkap frame setiap 1,5 detik, mengirimkannya ke backend, dan menampilkan status tingkat kemacetan secara real-time.
   - Algoritma **Majority Voting 5 Frame** akan menstabilkan hasil sehingga visual status tidak berkedip saat terjadi fluktuasi sesaat.
5. Klik **Hentikan** atau berpindah ke tab lain untuk mematikan stream webcam secara otomatis.

---

## 8. Pengujian Dataset Dashcam

Pengujian pada data dashcam diimplementasikan di `test_dashcam.py`:
- Membaca semua gambar pada folder `data/dashcam/`.
- Jika folder kosong atau belum memiliki gambar, program melewati proses dengan pesan informatif tanpa error.
- Menyimpan hasil klasifikasi ke `outputs/dashcam_results.csv` dan membuat visualisasi grid ke `outputs/dashcam_grid.png`.

### Perbedaan CCTV vs Dashcam:
Data latih utama berasal dari kamera CCTV statis dengan sudut pandang dari atas (*overhead / high angle*), sedangkan kamera dashcam mobil berada di sudut pandang rendah (*ground level / hood view*) di balik kaca depan dengan latar belakang dinamis (kap mobil, pohon pinggir jalan, gedung). Akibatnya, akurasi pada gambar dashcam murni berpotensi lebih rendah dibandingkan kamera CCTV statis.

---

## 9. Keterbatasan Model

1. **Variasi Sudut Kamera (CCTV vs Dashcam)**: Model dilatih pada kamera CCTV jalan tol / jembatan dengan sudut pandang atas. Penerapan pada kamera dashcam mobil memerlukan penyesuaian cropping ROI jalan agar kap mesin mobil tidak ikut teranalisis.
2. **Kondisi Malam Hari / Penerangan Ekstrim**: Pada malam hari tanpa penerangan jalan yang memadai, fitur tepi Canny dan warna HSV mengalami penurunan kontras.
3. **Kondisi Cuaca Hujan Deras**: Butiran air pada lensa kamera atau pantulan air di permukaan aspal dapat memunculkan tepi semu (*spurious edges*) yang terdeteksi oleh operator Canny.
4. **Oklusi Kendaraan Besar**: Truk kontainer atau bus besar di depan kamera dapat menutupi sebagian besar ROI jalan dan diinterpretasikan sebagai kemacetan tinggi karena menutupi tekstur aspal.

---

## 10. Ide Pengembangan Lanjutan

1. **Estimasi Kecepatan dengan Optical Flow (Farneback)**: Menggabungkan fitur densitas spasial dengan estimasi vektor kecepatan aliran optik antar dua frame berurutan untuk membedakan kendaraan yang sedang melaju kencang vs kendaraan yang macet berhenti.
2. **Adaptive ROI Berdasarkan Garis Marka Jalan (Hough Lines)**: Menggantikan pemotongan statis 35% dengan deteksi garis horizon dan batas tepi jalan secara otomatis menggunakan transformasi Hough.
3. **Normalisasi Pencahayaan Adaptif (CLAHE)**: Menerapkan *Contrast Limited Adaptive Histogram Equalization* pada kanal Value HSV sebelum ekstraksi fitur untuk meningkatkan keandalan di malam hari atau saat mendung.
4. **Integrasi Sensor IoT & Dashboard Multi-Kamera**: Mengembangkan endpoint MQTT atau WebSocket untuk menghubungkan puluhan titik kamera lalu lintas kota secara terpusat.
