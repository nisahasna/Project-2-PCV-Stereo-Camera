"""
LANGKAH 1 - Ambil gambar chessboard (pasangan kiri & kanan) dari kamera stereo.

Kontrol:
  SPASI : simpan pasangan gambar (hanya jika chessboard terdeteksi di KEDUA kamera)
  a     : toggle auto-capture (simpan otomatis tiap 2 detik)
  d     : matikan/nyalakan deteksi chessboard (untuk cek apakah lag karena deteksi)
  q     : keluar

Target: 20-30 pasangan dari berbagai posisi (tengah, pojok, dekat, jauh) dan
kemiringan (miring kiri/kanan/atas/bawah ~30 derajat).
"""
import os
import time

import cv2

import config as C
from stereo_utils import open_camera, read_camera, release, fit_width, put_text, FPSCounter

FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
PREVIEW_W = 640
DETECT_W = 400   # deteksi di gambar kecil supaya preview tidak macet


def detect_preview(img, detect=True):
    s = PREVIEW_W / img.shape[1]
    small = cv2.resize(img, None, fx=s, fy=s)
    if not detect:
        return False, small
    d = DETECT_W / small.shape[1]
    gray = cv2.cvtColor(cv2.resize(small, None, fx=d, fy=d), cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, C.CHESSBOARD_SIZE, FLAGS)
    if found:
        cv2.drawChessboardCorners(small, C.CHESSBOARD_SIZE, corners / d, found)
    return found, small


def main():
    dl = os.path.join(C.CALIB_DIR, "left")
    dr = os.path.join(C.CALIB_DIR, "right")
    os.makedirs(dl, exist_ok=True)
    os.makedirs(dr, exist_ok=True)
    # lanjutkan nomor dari file terakhir (aman walau ada file yang sudah dihapus)
    nums = [int(f[5:8]) for f in os.listdir(dl) if f.startswith("pair_") and f.endswith(".png")]
    count = max(nums) + 1 if nums else 0

    caps = open_camera()
    auto, last_auto, detect = False, 0.0, True
    fps_counter = FPSCounter()
    while True:
        ok, left, right = read_camera(caps)
        if not ok:
            print("[ERROR] Gagal membaca kamera")
            break
        fl, vl = detect_preview(left, detect)
        fr, vr = detect_preview(right, detect)
        both = fl and fr
        vis = cv2.hconcat([vl, vr])
        put_text(vis, f"Tersimpan: {count}  Auto: {'ON' if auto else 'OFF'}  "
                      f"Deteksi: {'ON' if detect else 'OFF (d)'}  FPS: {fps_counter.tick():.1f}", (10, 25))
        put_text(vis, "KIRI OK" if fl else "KIRI -", (10, 50), (0, 255, 0) if fl else (0, 0, 255))
        put_text(vis, "KANAN OK" if fr else "KANAN -", (PREVIEW_W + 10, 50), (0, 255, 0) if fr else (0, 0, 255))
        cv2.imshow("Capture Kalibrasi (SPASI=simpan, a=auto, q=keluar)", fit_width(vis))

        key = cv2.waitKey(1) & 0xFF
        save = key == ord(" ") or (auto and time.time() - last_auto > 2.0)
        if save and both:
            cv2.imwrite(os.path.join(dl, f"pair_{count:03d}.png"), left)
            cv2.imwrite(os.path.join(dr, f"pair_{count:03d}.png"), right)
            print(f"[OK] pasangan {count:03d} disimpan")
            count += 1
            last_auto = time.time()
        elif key == ord(" "):
            print("[!] Chessboard belum terdeteksi di kedua kamera")
        if key == ord("a"):
            auto = not auto
        if key == ord("d"):
            detect = not detect
        if key == ord("q"):
            break
    release(caps)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
