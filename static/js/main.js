/**
 * Sistem Deteksi Kemacetan Lalu Lintas
 * JavaScript Murni (Offline, Tanpa Library Eksternal)
 */

document.addEventListener("DOMContentLoaded", () => {
    initTabs();
    initUploadTab();
    initCameraTab();
    initAboutTab();
});

/* ==========================================================================
   1. Navigasi Tab
   ========================================================================== */
function initTabs() {
    const tabBtns = document.querySelectorAll(".tab-btn");
    const tabContents = document.querySelectorAll(".tab-content");

    tabBtns.forEach(btn => {
        btn.addEventListener("click", () => {
            const targetId = btn.getAttribute("data-tab");

            // Jika sedang live kamera dan berpindah tab, hentikan kamera
            if (targetId !== "tab-camera" && typeof stopCameraStream === "function") {
                stopCameraStream();
            }

            tabBtns.forEach(b => b.classList.remove("active"));
            tabContents.forEach(c => c.classList.remove("active"));

            btn.classList.add("active");
            const targetContent = document.getElementById(targetId);
            if (targetContent) {
                targetContent.classList.add("active");
            }
        });
    });
}

/* ==========================================================================
   2. Tab 1: Upload Gambar
   ========================================================================== */
function initUploadTab() {
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("fileInput");
    const uploadPreviewBox = document.getElementById("uploadPreviewBox");
    const uploadPreviewImg = document.getElementById("uploadPreviewImg");
    const btnAnalyze = document.getElementById("btnAnalyze");
    const uploadResultBox = document.getElementById("uploadResultBox");
    const uploadAlert = document.getElementById("uploadAlert");

    let currentFile = null;

    if (!dropzone || !fileInput) return;

    // Klik dropzone untuk memilih file
    dropzone.addEventListener("click", () => fileInput.click());

    // Drag and drop event
    ["dragenter", "dragover"].forEach(evtName => {
        dropzone.addEventListener(evtName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.add("dragover");
        });
    });

    ["dragleave", "drop"].forEach(evtName => {
        dropzone.addEventListener(evtName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.remove("dragover");
        });
    });

    dropzone.addEventListener("drop", (e) => {
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleSelectedFile(files[0]);
        }
    });

    fileInput.addEventListener("change", (e) => {
        if (fileInput.files.length > 0) {
            handleSelectedFile(fileInput.files[0]);
        }
    });

    function handleSelectedFile(file) {
        uploadAlert.style.display = "none";

        // Validasi tipe file
        const validTypes = ["image/jpeg", "image/png", "image/bmp", "image/jpg"];
        if (!validTypes.includes(file.type)) {
            showUploadError("Format file tidak didukung. Harap pilih gambar JPEG, PNG, atau BMP.");
            return;
        }

        // Validasi ukuran file (maks 10 MB)
        if (file.size > 10 * 1024 * 1024) {
            showUploadError("Ukuran file terlalu besar. Maksimal 10 MB.");
            return;
        }

        currentFile = file;
        const reader = new FileReader();
        reader.onload = (e) => {
            uploadPreviewImg.src = e.target.result;
            uploadPreviewBox.style.display = "flex";
            btnAnalyze.disabled = false;
            uploadResultBox.style.display = "none";
        };
        reader.readAsDataURL(file);
    }

    function showUploadError(msg) {
        uploadAlert.textContent = msg;
        uploadAlert.style.display = "block";
    }

    // Tombol Analisis
    btnAnalyze.addEventListener("click", async () => {
        if (!currentFile) return;

        btnAnalyze.disabled = true;
        btnAnalyze.textContent = "Sedang Menganalisis...";
        uploadAlert.style.display = "none";

        const formData = new FormData();
        formData.append("image", currentFile);

        try {
            const resp = await fetch("/predict", {
                method: "POST",
                body: formData
            });

            const data = await resp.json();

            if (!resp.ok || !data.success) {
                showUploadError(data.error || "Gagal menganalisis gambar.");
                btnAnalyze.disabled = false;
                btnAnalyze.textContent = "Analisis Kemacetan";
                return;
            }

            renderUploadResult(data);

        } catch (err) {
            showUploadError("Koneksi ke server gagal: " + err.message);
        } finally {
            btnAnalyze.disabled = false;
            btnAnalyze.textContent = "Analisis Kemacetan";
        }
    });

    function renderUploadResult(data) {
        uploadResultBox.style.display = "block";

        // 1. Status Badge
        const statusBadge = document.getElementById("uploadStatusBadge");
        statusBadge.className = "status-badge " + data.label;
        document.getElementById("uploadStatusText").textContent = data.label;
        document.getElementById("uploadConfidenceText").textContent = data.confidence.toFixed(1) + "%";

        // 2. Daftar Probabilitas
        const probContainer = document.getElementById("uploadProbContainer");
        probContainer.innerHTML = "";

        const orderedClasses = ["Lancar", "Ramai", "Padat"];
        orderedClasses.forEach(cls => {
            const val = data.probabilities[cls] || 0;
            const item = document.createElement("div");
            item.className = "prob-item";
            item.innerHTML = `
                <div class="prob-item-header">
                    <span>${cls}</span>
                    <span>${val.toFixed(1)}%</span>
                </div>
                <div class="prob-track">
                    <div class="prob-fill ${cls}" style="width: ${val}%;"></div>
                </div>
            `;
            probContainer.appendChild(item);
        });

        // 3. Tampilkan gambar dengan visualisasi ROI
        if (data.annotated_image) {
            uploadPreviewImg.src = data.annotated_image;
        }
    }
}

/* ==========================================================================
   3. Tab 2: Kamera Live (Webcam)
   ========================================================================== */
let cameraStream = null;
let cameraInterval = null;
let isProcessingFrame = false;
const votingHistory = []; // Maksimal 5 prediksi terakhir untuk smoothing
const graphHistory = [];  // Maksimal 30 data untuk grafik riwayat canvas

function stopCameraStream() {
    if (cameraInterval) {
        clearInterval(cameraInterval);
        cameraInterval = null;
    }
    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
    }
    const video = document.getElementById("cameraVideo");
    if (video) {
        video.srcObject = null;
        video.style.display = "none";
    }
    const placeholder = document.getElementById("cameraPlaceholder");
    if (placeholder) placeholder.style.display = "block";

    const btnStart = document.getElementById("btnCameraStart");
    const btnStop = document.getElementById("btnCameraStop");
    if (btnStart) btnStart.disabled = false;
    if (btnStop) btnStop.disabled = true;

    isProcessingFrame = false;
}

function initCameraTab() {
    const video = document.getElementById("cameraVideo");
    const cameraSelect = document.getElementById("cameraSelect");
    const btnStart = document.getElementById("btnCameraStart");
    const btnStop = document.getElementById("btnCameraStop");
    const cameraAlert = document.getElementById("cameraAlert");
    const placeholder = document.getElementById("cameraPlaceholder");
    const hiddenCanvas = document.getElementById("hiddenCanvas");

    if (!btnStart || !video) return;

    // Deteksi daftar kamera yang tersedia
    async function populateCameras() {
        if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
            cameraSelect.innerHTML = `<option value="">Kamera Default</option>`;
            return;
        }
        try {
            const devices = await navigator.mediaDevices.enumerateDevices();
            const videoDevices = devices.filter(d => d.kind === "videoinput");
            cameraSelect.innerHTML = "";
            if (videoDevices.length === 0) {
                cameraSelect.innerHTML = `<option value="">Tidak ada kamera terdeteksi</option>`;
                return;
            }
            videoDevices.forEach((dev, idx) => {
                const opt = document.createElement("option");
                opt.value = dev.deviceId;
                opt.textContent = dev.label || `Kamera ${idx + 1}`;
                cameraSelect.appendChild(opt);
            });
        } catch (e) {
            cameraSelect.innerHTML = `<option value="">Kamera Default</option>`;
        }
    }

    populateCameras();

    btnStart.addEventListener("click", async () => {
        cameraAlert.style.display = "none";

        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            showCameraError("Peramban Anda tidak mendukung akses webcam (getUserMedia).");
            return;
        }

        const deviceId = cameraSelect.value;
        const constraints = {
            video: deviceId ? { deviceId: { exact: deviceId } } : { width: 640, height: 480 }
        };

        try {
            cameraStream = await navigator.mediaDevices.getUserMedia(constraints);
            video.srcObject = cameraStream;
            video.style.display = "block";
            placeholder.style.display = "none";

            btnStart.disabled = true;
            btnStop.disabled = false;

            // Tunggu video siap diputar
            await video.play();

            // Mulai polling capture frame tiap 1,5 detik
            cameraInterval = setInterval(captureAndSendFrame, 1500);

            // Perbarui daftar kamera jika label baru terbuka setelah izin diberikan
            populateCameras();

        } catch (err) {
            console.error("Camera error:", err);
            let msg = "Gagal mengakses webcam: " + err.message;
            if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
                msg = "Akses webcam ditolak oleh pengguna atau sistem. Harap izinkan akses kamera di peramban.";
            } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
                msg = "Kamera tidak ditemukan pada perangkat Anda.";
            }
            showCameraError(msg);
            stopCameraStream();
        }
    });

    btnStop.addEventListener("click", () => {
        stopCameraStream();
    });

    function showCameraError(msg) {
        cameraAlert.textContent = msg;
        cameraAlert.style.display = "block";
    }

    // Fungsi capture frame dan kirim ke backend
    async function captureAndSendFrame() {
        // Jangan kirim request baru sebelum request sebelumnya selesai
        if (isProcessingFrame) return;
        if (!cameraStream || video.videoWidth === 0) return;

        isProcessingFrame = true;

        try {
            hiddenCanvas.width = video.videoWidth;
            hiddenCanvas.height = video.videoHeight;
            const ctx = hiddenCanvas.getContext("2d");
            ctx.drawImage(video, 0, 0, hiddenCanvas.width, hiddenCanvas.height);

            // Kompres ke JPEG blob kualitas 0.8
            hiddenCanvas.toBlob(async (blob) => {
                if (!blob) {
                    isProcessingFrame = false;
                    return;
                }

                const formData = new FormData();
                formData.append("image", blob, "live_frame.jpg");

                try {
                    const resp = await fetch("/predict", {
                        method: "POST",
                        body: formData
                    });
                    const data = await resp.json();

                    if (resp.ok && data.success) {
                        updateLiveResults(data);
                    }
                } catch (e) {
                    console.warn("Prediksi frame gagal:", e);
                } finally {
                    isProcessingFrame = false;
                }
            }, "image/jpeg", 0.8);

        } catch (err) {
            console.error("Frame capture error:", err);
            isProcessingFrame = false;
        }
    }

    function updateLiveResults(data) {
        // 1. Voting Smoothing dari 5 prediksi terakhir
        votingHistory.push(data.label);
        if (votingHistory.length > 5) {
            votingHistory.shift();
        }

        // Hitung suara terbanyak (majority voting)
        const counts = {};
        votingHistory.forEach(lbl => counts[lbl] = (counts[lbl] || 0) + 1);
        let smoothedLabel = data.label;
        let maxCount = 0;
        for (const [lbl, cnt] of Object.entries(counts)) {
            if (cnt > maxCount) {
                maxCount = cnt;
                smoothedLabel = lbl;
            }
        }

        // Tampilkan badge status
        const liveBadge = document.getElementById("liveStatusBadge");
        liveBadge.className = "status-badge " + smoothedLabel;
        document.getElementById("liveStatusText").textContent = smoothedLabel;
        document.getElementById("liveConfidenceText").textContent = data.confidence.toFixed(1) + "%";

        // Tampilkan probabilitas
        const probContainer = document.getElementById("liveProbContainer");
        probContainer.innerHTML = "";
        ["Lancar", "Ramai", "Padat"].forEach(cls => {
            const val = data.probabilities[cls] || 0;
            const item = document.createElement("div");
            item.className = "prob-item";
            item.innerHTML = `
                <div class="prob-item-header">
                    <span>${cls}</span>
                    <span>${val.toFixed(1)}%</span>
                </div>
                <div class="prob-track">
                    <div class="prob-fill ${cls}" style="width: ${val}%;"></div>
                </div>
            `;
            probContainer.appendChild(item);
        });

        // 2. Simpan ke history grafik (maks 30 titik)
        graphHistory.push({
            label: smoothedLabel,
            confidence: data.confidence,
            time: new Date().toLocaleTimeString()
        });
        if (graphHistory.length > 30) {
            graphHistory.shift();
        }

        // Gambar ulang grafik canvas
        drawHistoryChart();
    }

    function drawHistoryChart() {
        const canvas = document.getElementById("historyCanvas");
        if (!canvas) return;

        // Pastikan ukuran canvas sinkron dengan CSS
        canvas.width = canvas.parentElement.clientWidth - 24;
        canvas.height = 90;

        const ctx = canvas.getContext("2d");
        const w = canvas.width;
        const h = canvas.height;

        ctx.clearRect(0, 0, w, h);

        if (graphHistory.length < 2) return;

        // Garis batas grid
        ctx.strokeStyle = "#e2e8f0";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(0, h * 0.25); ctx.lineTo(w, h * 0.25);
        ctx.moveTo(0, h * 0.50); ctx.lineTo(w, h * 0.50);
        ctx.moveTo(0, h * 0.75); ctx.lineTo(w, h * 0.75);
        ctx.stroke();

        // Gambar garis keyakinan
        const step = w / (Math.max(graphHistory.length - 1, 1));

        ctx.beginPath();
        ctx.lineWidth = 2.5;
        ctx.strokeStyle = "#2563eb";

        graphHistory.forEach((pt, i) => {
            const x = i * step;
            // Map confidence 0-100 ke koordinat Y
            const y = h - (pt.confidence / 100) * (h - 15) - 5;
            if (i === 0) {
                ctx.moveTo(x, y);
            } else {
                ctx.lineTo(x, y);
            }
        });
        ctx.stroke();

        // Gambar titik lingkaran berdasarkan status
        const colorMap = {
            "Lancar": "#10b981",
            "Ramai": "#f59e0b",
            "Padat": "#ef4444"
        };

        graphHistory.forEach((pt, i) => {
            const x = i * step;
            const y = h - (pt.confidence / 100) * (h - 15) - 5;

            ctx.fillStyle = colorMap[pt.label] || "#2563eb";
            ctx.beginPath();
            ctx.arc(x, y, 3.5, 0, Math.PI * 2);
            ctx.fill();
        });
    }
}

/* ==========================================================================
   4. Tab 3: Tentang Model & Evaluasi
   ========================================================================== */
async function initAboutTab() {
    const tableBody = document.getElementById("comparisonTableBody");
    if (!tableBody) return;

    try {
        const resp = await fetch("/api/model-info");
        const data = await resp.json();

        if (!resp.ok || !data.success) {
            tableBody.innerHTML = `<tr><td colspan="5" style="text-align:center; color:#ef4444;">Model belum dilatih. Silakan jalankan python train.py terlebih dahulu.</td></tr>`;
            return;
        }

        const meta = data.metadata;
        const selectedModel = meta.selected_model_name;

        // Update ringkasan kartu
        document.getElementById("statModelName").textContent = selectedModel;
        if (meta.models_evaluation && meta.models_evaluation[selectedModel]) {
            const m = meta.models_evaluation[selectedModel];
            document.getElementById("statAccuracy").textContent = (m.test_accuracy * 100).toFixed(1) + "%";
            document.getElementById("statMacroF1").textContent = m.test_macro_f1.toFixed(4);
            document.getElementById("statCVScore").textContent = m.cv_f1_macro_mean.toFixed(4);
        }

        // Tampilkan tabel perbandingan
        tableBody.innerHTML = "";
        const tableData = data.comparison_table || [];

        if (tableData.length === 0 && meta.models_evaluation) {
            // Bangun dari metadata jika CSV tidak dibaca
            for (const [name, m] of Object.entries(meta.models_evaluation)) {
                tableData.push({
                    "Model": name,
                    "CV F1-Macro": `${m.cv_f1_macro_mean.toFixed(4)} ± ${m.cv_f1_macro_std.toFixed(4)}`,
                    "Test Accuracy": `${(m.test_accuracy).toFixed(4)}`,
                    "Test Macro-F1": `${(m.test_macro_f1).toFixed(4)}`,
                    "Best Parameters": JSON.stringify(m.best_params)
                });
            }
        }

        tableData.forEach(row => {
            const isBest = row["Model"] === selectedModel;
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td>
                    <strong>${row["Model"]}</strong>
                    ${isBest ? '<span class="badge-best">Model Terpilih</span>' : ''}
                </td>
                <td>${row["CV F1-Macro"]}</td>
                <td><strong>${(parseFloat(row["Test Accuracy"]) * 100).toFixed(2)}%</strong></td>
                <td><strong>${parseFloat(row["Test Macro-F1"]).toFixed(4)}</strong></td>
                <td><code style="font-size:0.8rem;">${row["Best Parameters"]}</code></td>
            `;
            tableBody.appendChild(tr);
        });

    } catch (e) {
        console.warn("Gagal memuat info model:", e);
    }
}
