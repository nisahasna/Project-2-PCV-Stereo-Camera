# Proyek 2 – Pengukuran Subjek dan Objek dengan Stereo Camera

**Mata Kuliah:** Pengolahan Citra dan Video  
**Nama / NRP:** Anisa Hasna Mufida / 5024241071  
**Video Demo:** (https://drive.google.com/file/d/1PzUmTyp2SZxDqAIB01KD3rHPNwIMHTeZ/view?usp=sharing)

---

## 1. Deskripsi Proyek
Program ini bertujuan untuk mengukur **jarak** dan **ukuran sebenarnya (dalam sentimeter)** dari seorang subjek (mahasiswa) beserta objek yang dipegangnya menggunakan **video dari stereo camera** yang dikalibrasi secara mandiri. Seluruh proses diimplementasikan hanya menggunakan **OpenCV** dan **NumPy**, dilengkapi tampilan **FPS secara real-time** serta **perbandingan dengan pendekatan single camera**.

---

## 2. Perangkat dan Setup
- **Kamera:** Stereo camera eksternal lab (terbaca sebagai 2 device kamera terpisah / mode dual, resolusi 640 × 480 per kamera, 30 FPS).
- **Papan Kalibrasi (Chessboard):** Pola 10 × 7 kotak (9 × 6 *inner corners*) dengan ukuran tiap kotak 2.5 cm × 2.5 cm.
- **Subjek:** Mahasiswa dengan tinggi asli 160.0 cm, berdiri di depan kamera pada jarak referensi sekitar 250.0 cm.
- **Objek yang Dipegang:** iPad dengan ukuran asli 25.0 cm × 19.0 cm × 1.0 cm (Panjang × Lebar × Tebal).
- **Library:** Python, OpenCV (cv2), dan NumPy (numpy).

---

## 3. Struktur File & Cara Menjalankan
| File | Fungsi |
|---|---|
| `config.py` | Konfigurasi kamera, ukuran chessboard, parameter SGBM, rentang warna HSV objek, judul jendela, dan nilai *ground truth*. |
| `stereo_utils.py` | Utilitas pembacaan kamera (*threaded*), pemuatan parameter kalibrasi, rektifikasi, dan penghitung FPS. |
| `00_check_camera.py` | Pengecekan indeks, resolusi, dan FPS kamera yang terhubung. |
| `01_capture_calib.py` | Pengambilan pasangan gambar chessboard dari kedua kamera. |
| `02_calibrate.py` | Kalibrasi intrinsik tiap kamera, kalibrasi stereo, rektifikasi, dan pembuatan laporan kalibrasi. |
| `03_record_video.py` | Perekaman video stereo (*side-by-side*: kiri \| kanan). |
| `04_rectify_check.py` | Verifikasi visual rektifikasi pada frame video menggunakan garis epipolar horizontal. |
| `05_hsv_tuner.py` | Penentuan rentang warna HSV objek yang dipegang. |
| `06_measure.py` | Program utama: rektifikasi, perhitungan disparity, pengukuran subjek & objek, FPS, perbandingan single camera, dan evaluasi. |

### Cara Menjalankan
```bash
pip install -r requirements.txt
python 01_capture_calib.py
python 02_calibrate.py
python 03_record_video.py
python 04_rectify_check.py data/videos/<nama_video>.avi
python 05_hsv_tuner.py data/videos/<nama_video>.avi
python 06_measure.py data/videos/<nama_video>.avi
```

---

## 4. Metode

### 4.1 Kalibrasi Kamera & Kalibrasi Stereo
Pengambilan gambar chessboard dilakukan dari berbagai posisi dan kemiringan menggunakan `01_capture_calib.py`, kemudian diproses dengan `cv2.calibrateCamera` (untuk tiap kamera) dan `cv2.stereoCalibrate` (untuk hubungan geometri antar kamera) pada `02_calibrate.py`.

Ringkasan hasil kalibrasi (dari [`output/calib_report.txt`](output/calib_report.txt)):
- **Jumlah pasangan valid:** 31 pasang gambar (`640 × 480`)
- **RMS Reprojection Error Kamera Kiri:** `0.2261 px`
- **RMS Reprojection Error Kamera Kanan:** `0.2327 px`
- **RMS Reprojection Error Stereo:** `0.4039 px`
- **Baseline ($B$):** `11.118 cm`
- **Focal Length setelah rektifikasi ($f$):** `585.61 px`

Matriks intrinsik hasil kalibrasi:
```text
K1 (Kiri) =
[[502.07   0.00 335.13]
 [  0.00 501.07 236.20]
 [  0.00   0.00   1.00]]

K2 (Kanan) =
[[507.81   0.00 332.30]
 [  0.00 506.62 234.87]
 [  0.00   0.00   1.00]]
```

### 4.2 Rectification
Rektifikasi dilakukan menggunakan `cv2.stereoRectify`, `cv2.initUndistortRectifyMap`, dan `cv2.remap` untuk menghilangkan distorsi lensa sekaligus menyejajarkan garis epipolar kedua gambar agar horizontal.

Hasil verifikasi kuantitatif dari seluruh sudut chessboard setelah rektifikasi menunjukkan **selisih baris ($|\Delta y|$) rata-rata sebesar `0.369 px`** (maksimum `1.948 px`), sehingga titik yang sama pada gambar kiri dan kanan berada pada baris yang sejajar.

**Bukti rektifikasi pada pasangan chessboard** (atas: sebelum rektifikasi, bawah: sesudah rektifikasi):

![Rectification Check Chessboard](output/rectified_check.png)

**Bukti rektifikasi pada frame video** (garis horizontal memotong titik yang sama di gambar kiri dan kanan):

![Rectification Check Video](output/rectified_video_check.png)

### 4.3 Disparity dan Jarak
Perhitungan peta disparity dilakukan pada resolusi skala 50% (`PROC_SCALE = 0.5`) menggunakan algoritma **StereoSGBM** (`cv2.StereoSGBM_create`, `numDisparities = 64`, `blockSize = 5`, mode `SGBM_3WAY`) yang diikuti *median blur* $5 \times 5$ untuk meredam noise.

Dari nilai disparity $d$ (piksel), jarak objek dari kamera ($Z$, dalam cm) dihitung dengan prinsip triangulasi stereo:

$$Z = \frac{f \cdot B}{d}$$

dengan $f$ adalah *focal length* setelah rektifikasi (dalam piksel pada skala pemrosesan) dan $B$ adalah *baseline* antar kedua kamera (`11.118 cm`).

### 4.4 Segmentasi dan Pengukuran
- **Segmentasi Subjek (Orang):** Menggunakan *depth-based background subtraction* (`PERSON_SEG_MODE = "depth_bg"`). Pada 60 frame pertama saat ruangan kosong, program mempelajari peta disparity background ($d_{\text{bg}}$). Piksel dianggap sebagai subjek apabila berada dalam rentang jarak `55–280 cm` dan memiliki disparity lebih besar dari background ($d > d_{\text{bg}} + 2.5\text{ px}$). Cara ini mencegah dinding, plafon, maupun lemari ikut terdeteksi.
- **Segmentasi Objek (iPad):** Menggunakan *color thresholding* pada ruang warna HSV (`H: 96–115, S: 35–90, V: 130–200`) yang dibatasi pada area dada/tangan subjek, lalu dicari kontur terbesarnya.
- **Perhitungan Ukuran Sebenarnya (cm):** Nilai jarak $Z$ diambil dari **median** disparity di bagian tengah mask (untuk menghindari noise di tepi), lalu ukuran piksel dikonversi ke sentimeter dengan:

$$S = \frac{s_{\text{px}} \cdot Z}{f}$$

  - Tinggi subjek dihitung dari tinggi *bounding box* subjek.
  - Panjang dan lebar objek dihitung dari `cv2.minAreaRect` kontur objek.
  - Tebal objek diestimasi dari rentang kedalaman (persentil ke-90 dikurangi persentil ke-10) pada permukaan objek.
  - Untuk menstabilkan angka tampilan, digunakan *rolling median* 15 frame terakhir.

### 4.5 Tampilan Program & FPS
Program menampilkan jendela gabungan yang memuat kamera kiri ter-rektifikasi (dengan kotak deteksi subjek dan objek), peta disparity berwarna, **FPS secara real-time**, serta tabel ringkasan hasil stereo vs single camera. Rata-rata kecepatan pemrosesan video adalah **26.4 FPS**.

![Hasil Pengukuran Stereo Camera](output/measurement_preview.png)

---

## 5. Hasil dan Evaluasi
Pengujian dilakukan pada video `stereo_20261207_043306.avi` (1113 frame, 30 FPS) dan dibandingkan dengan ukuran asli hasil pengukuran manual (sumber: [`output/stereo_20261207_043306_eval.md`](output/stereo_20261207_043306_eval.md)):

| Besaran | Ukuran Asli (cm) | Hasil Program (median ± std) | Error Absolut (cm) | Error (%) |
|---|---:|---:|---:|---:|
| Jarak subjek | 250.0 | 228.4 ± 49.6 | 21.6 | 8.6% |
| Tinggi subjek (Stereo) | 160.0 | 130.1 ± 22.1 | 29.9 | 18.7% |
| Panjang objek – iPad (Stereo) | 25.0 | 22.5 ± 1.4 | 2.5 | 10.1% |
| Lebar objek – iPad (Stereo) | 19.0 | 17.6 ± 1.6 | 1.4 | 7.6% |
| Tebal objek – iPad (Stereo) | 1.0 | 4.6 ± 2.4 | 3.6 | 361.8% |
| Tinggi subjek (Single Cam) | 160.0 | 116.1 ± 15.7 | 43.9 | 27.4% |
| Panjang objek – iPad (Single Cam) | 25.0 | 20.5 ± 9.1 | 4.5 | 18.0% |
| Lebar objek – iPad (Single Cam) | 19.0 | 16.4 ± 5.5 | 2.6 | 13.7% |

---

## 6. Perbandingan dengan Single Camera
Pada metode **single camera**, informasi disparity tidak tersedia sehingga kamera tidak dapat mengetahui jarak objek secara langsung. Oleh karena itu, jarak harus diasumsikan tetap (`ASSUMED_DISTANCE_CM = 200.0 cm`).

| Besaran | Asli (cm) | Stereo Camera | Single Camera (Asumsi Z = 200 cm) |
|---|---:|---:|---:|
| Tinggi subjek | 160.0 | 130.1 cm (error 18.7%) | 116.1 cm (error 27.4%) |
| Panjang iPad | 25.0 | 22.5 ± 1.4 cm (error 10.1%) | 20.5 ± 9.1 cm (error 18.0%) |
| Lebar iPad | 19.0 | 17.6 ± 1.6 cm (error 7.6%) | 16.4 ± 5.5 cm (error 13.7%) |

Dari perbandingan di atas terlihat bahwa:
1. **Akurasi lebih baik:** Stereo camera menghasilkan error lebih kecil pada semua dimensi subjek dan objek karena jarak $Z$ diukur langsung dari disparity, bukan ditebak.
2. **Stabilitas saat bergerak jauh lebih tinggi:** Pada pengukuran objek (iPad), standar deviasi stereo hanya `1.4–1.6 cm`, sedangkan single camera mencapai `5.5–9.1 cm` karena setiap perubahan posisi subjek langsung membuat estimasi ukuran single camera meleset secara proporsional.

---

## 7. Analisis Error
Beberapa faktor yang menyebabkan selisih antara hasil program dan ukuran asli:
1. **Bagian kaki subjek sedikit terpotong pada tepi bawah frame:** Pada beberapa frame di video, bagian bawah kaki subjek berada sangat dekat atau sedikit keluar dari batas bawah gambar, sehingga tinggi *bounding box* yang terdeteksi lebih pendek dari tinggi badan sebenarnya (`130.1 cm` vs `160.0 cm`).
2. **Resolusi kedalaman pada objek tipis (tebal iPad `1.0 cm`):** Karena $\Delta Z \propto \frac{Z^2}{f \cdot B} \Delta d$, pada jarak ~2.2–2.3 m dengan baseline `11.1 cm`, noise disparity sekecil 0.5–1 piksel sudah menghasilkan variasi kedalaman beberapa sentimeter. Akibatnya ketebalan benda tipis `1.0 cm` berada di bawah batas resolusi kedalaman kamera stereo.
3. **Permukaan objek yang halus/minim tekstur:** Bagian belakang iPad berwarna polos sehingga SGBM sedikit lebih sensitif terhadap noise disparity dibandingkan permukaan bertekstur; sebagian tepi objek juga dapat terpotong sedikit oleh operasi morfologi/HSV.
4. **Sinkronisasi dua kamera USB terpisah:** Karena kamera stereo terbaca sebagai dua perangkat USB (`dual`), jeda kecil antar pengambilan frame kiri dan kanan saat subjek bergerak dapat menyebabkan variasi disparity sesaat.

---

## 8. Kesimpulan
Sistem pengukuran subjek dan objek berbasis stereo camera berhasil dibangun menggunakan OpenCV dan NumPy dengan kualitas kalibrasi yang baik (RMS stereo `0.4039 px`, rata-rata selisih baris rektifikasi `0.369 px`) dan performa pemrosesan real-time (**26.4 FPS**). Pengukuran dimensi objek (iPad) menghasilkan error **7.6%–10.1%** dengan stabilitas tinggi ($\text{std} \le 1.6\text{ cm}$), dan secara konsisten lebih akurat serta lebih stabil dibandingkan metode *single camera* yang bergantung pada asumsi jarak tetap.
