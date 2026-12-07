# Proyek 2 – Pengukuran Subjek dan Objek dengan Stereo Camera

**Mata Kuliah:** Pengolahan Citra dan Video
**Nama / NRP:** Anisa Hasna Mufida / 5024241071
**Video demo:** _link YouTube/Drive_

## 1. Deskripsi
Program mengukur jarak dan ukuran asli (cm) seorang subjek beserta objek yang dipegangnya dari **video stereo camera** yang dikalibrasi sendiri, hanya menggunakan **OpenCV + NumPy**. Program juga menampilkan **FPS** dan membandingkan hasil dengan pendekatan **single camera**.

## 2. Perangkat & Setup
- Kamera: _tipe kamera stereo lab, resolusi_
- Chessboard: _9×6 inner corners, kotak 2.5 cm_
- Objek: _IPad, ukuran asli P × L × T_

## 3. Cara Menjalankan
```bash
pip install -r requirements.txt
python 01_capture_calib.py       # ambil gambar chessboard
python 02_calibrate.py           # kalibrasi + rektifikasi
python 03_record_video.py        # rekam video
python 04_rectify_check.py data/videos/<video>.avi
python 05_hsv_tuner.py data/videos/<video>.avi
python 06_measure.py data/videos/<video>.avi
```

## 4. Metode
### 4.1 Kalibrasi
_Jumlah gambar, RMS kiri/kanan/stereo, baseline, matriks K (dari `output/calib_report.txt`)._

### 4.2 Rektifikasi
_Gambar `output/rectified_check.png` & `output/rectified_video_check.png`, selisih baris rata-rata (px)._

### 4.3 Disparity dan Jarak
StereoSGBM → disparity d. Jarak: Z = f·B / d.
_Screenshot peta disparity._

### 4.4 Pengukuran
- Orang: background subtraction MOG2 → bounding box → tinggi = h_px · Z / f
- Objek: threshold HSV → minAreaRect → panjang/lebar = px · Z / f; tebal = rentang kedalaman permukaan objek.

### 4.5 FPS
_Rata-rata FPS pemrosesan._

## 5. Hasil & Evaluasi
_Tempel tabel dari `output/<video>_eval.md` untuk tiap jarak._

## 6. Perbandingan dengan Single Camera
_Tabel tinggi orang/objek stereo vs single camera pada jarak 150/200/250 cm. Jelaskan: single camera harus mengasumsikan jarak sehingga error membesar saat jarak berubah, stereo mendapatkan jarak dari disparity._

## 7. Analisis Error
_Sumber error: kualitas kalibrasi, resolusi disparity pada jarak jauh (error Z ∝ Z²), segmentasi (rambut, kaki, bayangan), postur, objek tidak sejajar bidang kamera, dll._

## 8. Kesimpulan
_..._
