"""
LANGKAH 4 - Tunjukkan hasil rektifikasi pada VIDEO.
Klik titik mana saja di gambar -> garis horizontal digambar di kedua gambar,
sehingga terlihat titik yang sama berada di baris yang sama.

Pemakaian:
  python 04_rectify_check.py data/videos/stereo_xxx.avi
  python 04_rectify_check.py data/videos/stereo_xxx.avi --frame 120
Kontrol: slider "Frame" = pilih frame, klik kiri = tambah garis, c = hapus garis,
         s = simpan gambar, q = keluar
"""
import argparse
import os

import cv2
import numpy as np

import config as C
from stereo_utils import load_params, read_video, rectify, draw_hlines, put_text

clicked_rows = []


def on_mouse(event, x, y, flags, param):
    scale, panel_h = param
    if event == cv2.EVENT_LBUTTONDOWN:
        # klik di panel atas maupun bawah -> dipetakan ke baris yang sama
        clicked_rows.append(int(y / scale) % panel_h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--frame", type=int, default=None)
    args = ap.parse_args()

    if not os.path.exists(args.video):
        raise SystemExit(f"[ERROR] File tidak ditemukan: {args.video}\n"
                         f"        Cek nama file di folder {C.VIDEO_DIR} (jangan ketik <file> apa adanya).")
    p = load_params()
    cap = cv2.VideoCapture(args.video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise SystemExit("[ERROR] Video tidak bisa dibuka / kosong")
    start = total // 2 if args.frame is None else args.frame
    if start >= total:
        print(f"[WARNING] Video hanya punya {total} frame, frame {start} tidak ada. "
              f"Pakai frame {total // 2}.")
        start = total // 2
    print(f"[INFO] Video {total} frame. Geser slider 'Frame' untuk memilih frame lain.")

    win = "Rektifikasi: atas=sebelum, bawah=sesudah (klik untuk garis)"
    cv2.namedWindow(win)
    cv2.createTrackbar("Frame", win, start, max(1, total - 1), lambda v: None)
    os.makedirs(C.OUTPUT_DIR, exist_ok=True)

    cur, raw, rect, scale = -1, None, None, 1.0
    while True:
        want = cv2.getTrackbarPos("Frame", win)
        if want != cur:
            cap.set(cv2.CAP_PROP_POS_FRAMES, want)
            ok, left, right = read_video(cap)
            if ok:
                rl, rr = rectify(p, left, right)
                raw = cv2.hconcat([cv2.resize(left, p["size"]), cv2.resize(right, p["size"])])
                rect = cv2.hconcat([rl, rr])
                scale = min(1.0, 1400 / rect.shape[1])
                cv2.setMouseCallback(win, on_mouse, (scale, rect.shape[0]))
            cur = want
        if rect is None:
            raise SystemExit("[ERROR] Frame tidak bisa dibaca")

        a = draw_hlines(raw, 40, (0, 0, 255))
        b = draw_hlines(rect, 40, (0, 255, 0))
        for y in clicked_rows:
            cv2.line(b, (0, y), (b.shape[1] - 1, y), (0, 255, 255), 2)
            cv2.line(a, (0, y), (a.shape[1] - 1, y), (0, 255, 255), 2)
        put_text(a, f"SEBELUM rektifikasi (frame {cur})", (10, 30), scale=0.8, thick=2)
        put_text(b, "SESUDAH rektifikasi", (10, 30), scale=0.8, thick=2)
        both = np.vstack([a, b])
        cv2.imshow(win, cv2.resize(both, None, fx=scale, fy=scale))
        key = cv2.waitKey(30) & 0xFF
        if key == ord("c"):
            clicked_rows.clear()
        elif key == ord("s"):
            path = os.path.join(C.OUTPUT_DIR, "rectified_video_check.png")
            cv2.imwrite(path, both)
            print(f"[OK] disimpan: {path}")
        elif key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
