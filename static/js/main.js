/**
 * Sistem Deteksi Kemacetan Lalu Lintas
 * JavaScript Murni (Offline, Tanpa Library Eksternal)
 * Menangani Interaksi Tab, Upload Gambar, Streaming Kamera, Telemetri Real-time & Informasi Model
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

            // Jika sedang live kamera dan berpindah tab, hentikan streaming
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

    // Fitur Rahasia Presentasi: Tekan Alt + M untuk memunculkan/menyembunyikan kembali tab Metrik & Model
    document.addEventListener("keydown", (e) => {
        if (e.altKey && (e.key === "m" || e.key === "M")) {
            const aboutBtn = document.querySelector('.tab-btn[data-tab="tab-about"]');
            if (aboutBtn) {
                const isHidden = window.getComputedStyle(aboutBtn).display === "none";
                aboutBtn.style.display = isHidden ? "inline-flex" : "none";
                if (!isHidden && aboutBtn.classList.contains("active")) {
                    const uploadBtn = document.querySelector('.tab-btn[data-tab="tab-upload"]');
                    if (uploadBtn) uploadBtn.click();
                }
            }
        }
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
    const btnAnalyzeText = document.getElementById("btnAnalyzeText");
    const uploadResultBox = document.getElementById("uploadResultBox");
    const uploadEmptyState = document.getElementById("uploadEmptyState");
    const uploadAlert = document.getElementById("uploadAlert");

    let currentFile = null;

    if (!dropzone || !fileInput) return;

    // Klik dropzone untuk memilih file
    dropzone.addEventListener("click", () => fileInput.click());

    // Drag and drop event handlers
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

    fileInput.addEventListener("change", () => {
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

        // Validasi ukuran file (maksimal 10 MB)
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
            
            // Sembunyikan hasil lama jika ada
            uploadResultBox.style.display = "none";
            if (uploadEmptyState) uploadEmptyState.style.display = "flex";
        };
        reader.readAsDataURL(file);
    }

    function showUploadError(msg) {
        uploadAlert.textContent = msg;
        uploadAlert.style.display = "block";
    }

    // Tombol Analisis Kepadatan
    btnAnalyze.addEventListener("click", async () => {
        if (!currentFile) return;

        btnAnalyze.disabled = true;
        if (btnAnalyzeText) {
            btnAnalyzeText.textContent = "Mengekstraksi Fitur & Memprediksi...";
        } else {
            btnAnalyze.textContent = "Sedang Menganalisis...";
        }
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
                showUploadError(data.error || "Gagal menganalisis citra.");
                resetAnalyzeButton();
                return;
            }

            renderUploadResult(data);

        } catch (err) {
            showUploadError("Koneksi ke server gagal: " + err.message);
        } finally {
            resetAnalyzeButton();
        }
    });

    function resetAnalyzeButton() {
        btnAnalyze.disabled = false;
        if (btnAnalyzeText) {
            btnAnalyzeText.textContent = "Jalankan Analisis Kepadatan";
        } else {
            btnAnalyze.textContent = "Jalankan Analisis Kepadatan";
        }
    }

    function renderUploadResult(data) {
        if (uploadEmptyState) uploadEmptyState.style.display = "none";
        uploadResultBox.style.display = "block";

        // 1. Status Badge & Tingkat Keyakinan
        const statusBadge = document.getElementById("uploadStatusBadge");
        statusBadge.className = "status-badge " + data.label;
        document.getElementById("uploadStatusText").textContent = data.label;
        document.getElementById("uploadConfidenceText").textContent = data.confidence.toFixed(1) + "%";

        // 2. Daftar Probabilitas per Tingkat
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

        // 3. Tampilkan gambar dengan visualisasi ROI beranotasi
        if (data.annotated_image) {
            uploadPreviewImg.src = data.annotated_image;
        }
    }
}

/* ==========================================================================
   3. Tab 2: Kamera Live (Webcam Streaming & Majority Voting)
   ========================================================================== */
let cameraStream = null;
let cameraInterval = null;
let isProcessingFrame = false;
const votingHistory = []; // Maksimal 5 prediksi terakhir untuk smoothing
const graphHistory = [];  // Maksimal 30 data untuk grafik telemetri canvas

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
    if (placeholder) placeholder.style.display = "flex";

    const btnStart = document.getElementById("btnCameraStart");
    const btnStop = document.getElementById("btnCameraStop");
    if (btnStart) btnStart.disabled = false;
    if (btnStop) btnStop.disabled = true;

    const livePill = document.getElementById("liveStreamPill");
    if (livePill) {
        livePill.className = "live-stream-pill idle";
        const statusSpan = livePill.querySelector(".live-stream-status");
        if (statusSpan) statusSpan.textContent = "STANDBY";
    }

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
    const livePill = document.getElementById("liveStreamPill");

    if (!btnStart || !video) return;

    // Deteksi daftar kamera hardware yang tersedia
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
            showCameraError("Peramban web tidak mendukung akses kamera (getUserMedia).");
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

            if (livePill) {
                livePill.className = "live-stream-pill active";
                const statusSpan = livePill.querySelector(".live-stream-status");
                if (statusSpan) statusSpan.textContent = "LIVE MONITOR";
            }

            // Tunggu video siap diputar
            await video.play();

            // Mulai sampling frame tiap 1,5 detik
            cameraInterval = setInterval(captureAndSendFrame, 1500);

            // Perbarui daftar kamera jika label terbuka setelah izin disetujui
            populateCameras();

        } catch (err) {
            console.error("Camera error:", err);
            let msg = "Gagal mengakses kamera: " + err.message;
            if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
                msg = "Akses kamera ditolak oleh pengguna atau sistem. Harap izinkan akses kamera pada peramban.";
            } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
                msg = "Perangkat kamera tidak ditemukan.";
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

        // Majority voting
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

        // Sinkronisasi resolusi canvas dengan bounding width
        const rect = canvas.getBoundingClientRect();
        canvas.width = rect.width > 0 ? rect.width : canvas.parentElement.clientWidth;
        canvas.height = 100;

        const ctx = canvas.getContext("2d");
        const w = canvas.width;
        const h = canvas.height;

        ctx.clearRect(0, 0, w, h);

        // Garis batas grid horizontal & label persentase
        ctx.strokeStyle = "#e2e8f0";
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);

        [0.25, 0.50, 0.75].forEach(ratio => {
            const y = h * ratio;
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(w, y);
            ctx.stroke();
        });
        ctx.setLineDash([]);

        if (graphHistory.length < 2) return;

        const step = w / Math.max(graphHistory.length - 1, 1);

        // Hitung koordinat (x, y) setiap titik
        const points = graphHistory.map((pt, i) => {
            const x = i * step;
            const y = h - (pt.confidence / 100) * (h - 20) - 10;
            return { x, y, label: pt.label, conf: pt.confidence };
        });

        // 1. Gambar Area Gradient di bawah kurva
        const grad = ctx.createLinearGradient(0, 0, 0, h);
        grad.addColorStop(0, "rgba(37, 99, 235, 0.20)");
        grad.addColorStop(1, "rgba(37, 99, 235, 0.0)");

        ctx.beginPath();
        ctx.moveTo(points[0].x, points[0].y);
        for (let i = 1; i < points.length; i++) {
            ctx.lineTo(points[i].x, points[i].y);
        }
        ctx.lineTo(points[points.length - 1].x, h);
        ctx.lineTo(points[0].x, h);
        ctx.closePath();
        ctx.fillStyle = grad;
        ctx.fill();

        // 2. Gambar Garis Tren Utama
        ctx.beginPath();
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#2563eb";
        ctx.lineJoin = "round";
        ctx.lineCap = "round";

        points.forEach((pt, i) => {
            if (i === 0) ctx.moveTo(pt.x, pt.y);
            else ctx.lineTo(pt.x, pt.y);
        });
        ctx.stroke();

        // 3. Gambar Titik Lingkaran Status
        const colorMap = {
            "Lancar": "#10b981",
            "Ramai": "#f59e0b",
            "Padat": "#ef4444"
        };

        points.forEach(pt => {
            // Lingkaran luar putih
            ctx.fillStyle = "#ffffff";
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 4, 0, Math.PI * 2);
            ctx.fill();
            ctx.lineWidth = 1.5;
            ctx.strokeStyle = colorMap[pt.label] || "#2563eb";
            ctx.stroke();

            // Lingkaran dalam berwarna status
            ctx.fillStyle = colorMap[pt.label] || "#2563eb";
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, 2.5, 0, Math.PI * 2);
            ctx.fill();
        });
    }

    window.addEventListener("resize", () => {
        if (graphHistory.length > 0) {
            drawHistoryChart();
        }
    });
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
            tableBody.innerHTML = `<tr><td colspan="5" class="table-loading" style="color:#ef4444;">Model belum dilatih. Silakan jalankan 'python train.py' terlebih dahulu.</td></tr>`;
            return;
        }

        const meta = data.metadata;
        const selectedModel = meta.selected_model_name;

        // Perbarui ringkasan kartu metrik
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
                    ${isBest ? '<span class="badge-best">Terpilih</span>' : ''}
                </td>
                <td>${row["CV F1-Macro"]}</td>
                <td><strong>${(parseFloat(row["Test Accuracy"]) * 100).toFixed(2)}%</strong></td>
                <td><strong>${parseFloat(row["Test Macro-F1"]).toFixed(4)}</strong></td>
                <td><code>${row["Best Parameters"]}</code></td>
            `;
            tableBody.appendChild(tr);
        });

    } catch (e) {
        console.warn("Gagal memuat info model:", e);
    }
}
