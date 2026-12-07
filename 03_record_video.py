"""
LANGKAH 3 - Rekam video stereo (disimpan side-by-side: kiri | kanan).

Kontrol:
  r : mulai / berhenti merekam
  q : keluar

PENTING saat merekam:
  1. Mulai rekam saat scene KOSONG (~3 detik) -> untuk belajar background.
  2. Lalu masuk, berdiri tegak SELURUH badan terlihat (kepala s.d. kaki),
     pegang objek menghadap kamera, diam beberapa detik.
  3. Rekam beberapa jarak (mis. 150, 200, 250 cm) - bisa 1 video per jarak.
"""
import os
import time

import cv2

import config as C
from stereo_utils import open_camera, read_camera, release, fit_width, put_text, FPSCounter


def main():
    os.makedirs(C.VIDEO_DIR, exist_ok=True)
    caps = open_camera()
    fps_counter = FPSCounter()
    writer, recording, path = None, False, ""
    while True:
        ok, left, right = read_camera(caps)
        if not ok:
            print("[ERROR] Gagal membaca kamera")
            break
        fps = fps_counter.tick()
        sbs = cv2.hconcat([left, right])
        if recording:
            writer.write(sbs)
        vis = fit_width(sbs.copy(), 1280)
        put_text(vis, f"FPS kamera: {fps:.1f}", (10, 25))
        if recording:
            cv2.circle(vis, (vis.shape[1] - 25, 25), 10, (0, 0, 255), -1)
            put_text(vis, "REC", (vis.shape[1] - 80, 32), (0, 0, 255))
        cv2.imshow("Rekam Video Stereo (r=rekam, q=keluar)", vis)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("r"):
            if not recording:
                path = os.path.join(C.VIDEO_DIR, time.strftime("stereo_%Y%m%d_%H%M%S.avi"))
                rec_fps = max(5.0, round(fps))
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), rec_fps,
                                         (sbs.shape[1], sbs.shape[0]))
                recording = True
                print(f"[REC] Merekam ke {path} @ {rec_fps} fps")
            else:
                recording = False
                writer.release()
                print(f"[OK] Video disimpan: {path}")
        if key == ord("q"):
            break
    if writer is not None and recording:
        writer.release()
        print(f"[OK] Video disimpan: {path}")
    release(caps)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
