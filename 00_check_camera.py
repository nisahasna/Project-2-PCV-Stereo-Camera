"""
LANGKAH AWAL - Cek tipe kamera stereo di lab (tanpa memotong gambar).

Pemakaian:
  python 00_check_camera.py            -> cari semua kamera yang terdeteksi (index 0..4)
  python 00_check_camera.py 1          -> tampilkan frame MENTAH kamera index 1
  python 00_check_camera.py 1 2560 720 -> sekaligus minta resolusi 2560x720

Cara membaca hasil:
  - 1 jendela berisi 2 pemandangan yang hampir sama berdampingan (kiri|kanan),
    resolusi lebar (mis. 2560x720, 1280x480, 3840x1080)  -> CAMERA_MODE = "sbs"
  - Tiap index hanya berisi 1 pemandangan, dan ada 2 index yang aktif
    (mis. index 1 dan 2)                                    -> CAMERA_MODE = "dual"
Kontrol: q = keluar
"""
import sys

import cv2

from stereo_utils import put_text, fit_width, FPSCounter


def open_cam(i, w=None, h=None):
    backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
    cap = cv2.VideoCapture(i, backend)
    if w and h:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    return cap


def scan():
    print("Mencari kamera...")
    for i in range(5):
        cap = open_cam(i)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        if ok:
            print(f"  index {i}: AKTIF, resolusi default {frame.shape[1]}x{frame.shape[0]}")
        cap.release()
    print("Lalu jalankan: python 00_check_camera.py <index> untuk melihat gambarnya.")


def show(i, w=None, h=None):
    cap = open_cam(i, w, h)
    if not cap.isOpened():
        raise SystemExit(f"Kamera index {i} tidak bisa dibuka")
    fps_counter = FPSCounter()
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Gagal membaca frame")
            break
        vis = fit_width(frame.copy(), 1400)
        put_text(vis, f"index {i} | resolusi asli {frame.shape[1]}x{frame.shape[0]} | "
                      f"FPS {fps_counter.tick():.1f}", (10, 30), (0, 255, 255), 0.8, 2)
        cv2.imshow("Frame mentah kamera (q = keluar)", vis)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        scan()
    else:
        idx = int(sys.argv[1])
        w = int(sys.argv[2]) if len(sys.argv) > 3 else None
        h = int(sys.argv[3]) if len(sys.argv) > 3 else None
        show(idx, w, h)
