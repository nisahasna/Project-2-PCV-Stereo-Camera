"""
Konfigurasi project Stereo Camera - Pengolahan Citra dan Video.
UBAH NILAI-NILAI DI SINI sesuai kamera lab, chessboard, dan ukuran asli kamu.
"""

# ===================== KAMERA =====================
# "sbs"  = kamera stereo 1 kabel USB yang mengeluarkan 1 frame lebar (kiri | kanan)
# "dual" = 2 kamera terpisah (2 device index)
CAMERA_MODE = "dual"   # kamera external kamu terbaca sebagai 2 device: index 1 & 2

CAM_INDEX = 1          # dipakai jika CAMERA_MODE = "sbs"
CAM_INDEX_LEFT = 1     # dipakai jika CAMERA_MODE = "dual" (index 0 = webcam laptop)
CAM_INDEX_RIGHT = 2

# Untuk "sbs": lebar TOTAL frame (mis. 2560x720 -> tiap kamera 1280x720)
# Untuk "dual": resolusi TIAP kamera. Kalau salah satu kamera gagal terbuka /
# gambarnya macet (bandwidth USB tidak cukup), turunkan ke 640x480.
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Kalau gambar macet / patah-patah, coba ganti satu per satu:
CAMERA_BACKEND = "dshow"   # "dshow" | "msmf" | "any"
CAMERA_FOURCC = "MJPG"     # "MJPG" (hemat bandwidth USB) | "YUY2" | None (default kamera)
CAMERA_FPS = 30            # minta fps ke kamera; None = default

# Jika ternyata gambar kiri/kanan tertukar (objek dekat bergeser ke KANAN di
# gambar kanan, padahal seharusnya ke KIRI), ubah ke True.
SWAP_LR = False

# ===================== CHESSBOARD =====================
# Jumlah SUDUT DALAM (inner corners), bukan jumlah kotak!
# Papan 10x7 kotak -> inner corners (9, 6)
CHESSBOARD_SIZE = (9, 6)
SQUARE_SIZE_CM = 2.5   # ukur pakai penggaris! satuan cm -> semua hasil jadi cm

# ===================== PATH =====================
CALIB_DIR = "data/calib"              # data/calib/left, data/calib/right
PARAMS_FILE = "data/stereo_params.npz"
VIDEO_DIR = "data/videos"
OUTPUT_DIR = "output"

# ===================== DISPARITY (StereoSGBM) =====================
PROC_SCALE = 0.5            # proses di resolusi 50% supaya FPS lebih tinggi
SGBM_NUM_DISPARITIES = 64   # kelipatan 16 (pada resolusi yang sudah di-scale)
SGBM_BLOCK_SIZE = 5         # ganjil, 3..11

# ===================== SEGMENTASI =====================
# Mode deteksi orang berbasis kedalaman (disparity), supaya dinding/plafon tidak ikut:
#   "depth_bg"   : belajar kedalaman ruangan kosong di awal video (BG_FRAMES frame),
#                  paling bersih karena lemari/meja di pinggir juga ikut terbuang.
#   "depth_only" : tidak perlu awal video kosong; langsung ambil objek di rentang jarak
#                  PERSON_MIN_DIST_CM..PERSON_MAX_DIST_CM yang paling dekat ke tengah.
PERSON_SEG_MODE = "depth_bg"
PERSON_MIN_DIST_CM = 55.0
PERSON_MAX_DIST_CM = 280.0
DEPTH_BG_MARGIN = 2.5       # selisih disparity minimal terhadap background (px)

# Video HARUS diawali ~2-3 detik scene KOSONG (tanpa orang) jika pakai "depth_bg"
BG_FRAMES = 60
MIN_PERSON_AREA = 2000      # px (pada resolusi PROC_SCALE)
MIN_OBJECT_AREA = 150

# Rentang warna HSV objek (cari pakai 05_hsv_tuner.py). Sudah disesuaikan ke tablet abu-biru.
OBJECT_HSV_LOWER = (96, 35, 130)
OBJECT_HSV_UPPER = (115, 90, 200)

SMOOTH_WINDOW = 15          # median dari N frame terakhir agar angka stabil

# ===================== SINGLE CAMERA (pembanding) =====================
# Kamera tunggal tidak bisa tahu jarak -> harus MENGASUMSIKAN jarak tetap.
ASSUMED_DISTANCE_CM = 200.0

# ===================== TAMPILAN =====================
# Ubah judul jendela OpenCV yang muncul saat menjalankan 06_measure.py
WINDOW_TITLE = "Proyek 2 PCV - Pengukuran Stereo Camera"

# ===================== GROUND TRUTH (ukur manual!) =====================
GT_DISTANCE_CM = 250.0          # jarak orang ke kamera (ukur pakai meteran)
GT_PERSON_HEIGHT_CM = 160.0
GT_OBJECT_LENGTH_CM = 25.0      # sisi terpanjang yang menghadap kamera
GT_OBJECT_WIDTH_CM = 19.0
GT_OBJECT_THICKNESS_CM = 1.0    # tebal / kedalaman objek
