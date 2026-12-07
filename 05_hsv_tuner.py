"""
LANGKAH 5 - Cari rentang warna HSV objek yang kamu pegang.

Pemakaian: python 05_hsv_tuner.py data/videos/stereo_xxx.avi
Kontrol : SPASI = pause/play, q = selesai (nilai dicetak, salin ke config.py)
Tips    : pilih objek berwarna MENCOLOK & beda dari baju/background (mis. kotak hijau/biru).
"""
import argparse

import cv2
import numpy as np

import config as C
from stereo_utils import read_video, fit_width

WIN = "HSV Tuner"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    args = ap.parse_args()
    cap = cv2.VideoCapture(args.video)

    cv2.namedWindow(WIN)
    lo, hi = C.OBJECT_HSV_LOWER, C.OBJECT_HSV_UPPER
    for name, val, mx in [("H min", lo[0], 179), ("S min", lo[1], 255), ("V min", lo[2], 255),
                          ("H max", hi[0], 179), ("S max", hi[1], 255), ("V max", hi[2], 255)]:
        cv2.createTrackbar(name, WIN, int(val), mx, lambda v: None)

    paused, left = False, None
    while True:
        if not paused or left is None:
            ok, left, _ = read_video(cap)
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
        g = lambda n: cv2.getTrackbarPos(n, WIN)
        lower = (g("H min"), g("S min"), g("V min"))
        upper = (g("H max"), g("S max"), g("V max"))
        small = cv2.resize(left, None, fx=C.PROC_SCALE, fy=C.PROC_SCALE)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
        res = cv2.bitwise_and(small, small, mask=mask)
        cv2.imshow(WIN, fit_width(cv2.hconcat([small, res]), 1400))
        key = cv2.waitKey(30) & 0xFF
        if key == ord(" "):
            paused = not paused
        elif key == ord("q"):
            print(f"OBJECT_HSV_LOWER = {lower}")
            print(f"OBJECT_HSV_UPPER = {upper}")
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
