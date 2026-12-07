"""
LANGKAH 2 - Kalibrasi tiap kamera (mono) + kalibrasi stereo + rektifikasi.

Input : data/calib/left/*.png & data/calib/right/*.png
Output: data/stereo_params.npz, output/calib_report.txt, output/rectified_check.png
"""
import glob
import os
import sys

import cv2
import numpy as np

import config as C
from stereo_utils import draw_hlines, fit_width

CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)


def find_corners(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(
        gray, C.CHESSBOARD_SIZE, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        return None
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), CRITERIA)


def per_view_errors(objpts, imgpts, rvecs, tvecs, K, D):
    errs = []
    for o, i, r, t in zip(objpts, imgpts, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, D)
        d = i.reshape(-1, 2).astype(np.float64) - proj.reshape(-1, 2).astype(np.float64)
        errs.append(float(np.sqrt(np.mean(np.sum(d ** 2, axis=1)))))
    return errs


def main():
    no_show = "--no-show" in sys.argv
    os.makedirs(C.OUTPUT_DIR, exist_ok=True)
    files_l = sorted(glob.glob(os.path.join(C.CALIB_DIR, "left", "*.png")))
    if not files_l:
        raise SystemExit("[ERROR] Tidak ada gambar di data/calib/left. Jalankan 01_capture_calib.py dulu.")

    cols, rows = C.CHESSBOARD_SIZE
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * C.SQUARE_SIZE_CM

    objpoints, imgL, imgR, names = [], [], [], []
    size = None
    for fl in files_l:
        fr = os.path.join(C.CALIB_DIR, "right", os.path.basename(fl))
        if not os.path.exists(fr):
            continue
        il, ir = cv2.imread(fl), cv2.imread(fr)
        size = (il.shape[1], il.shape[0])
        cl, cr = find_corners(il), find_corners(ir)
        if cl is None or cr is None:
            print(f"[SKIP] {os.path.basename(fl)} - chessboard tidak lengkap")
            continue
        objpoints.append(objp)
        imgL.append(cl)
        imgR.append(cr)
        names.append(os.path.basename(fl))
    print(f"[INFO] {len(objpoints)} pasangan valid dari {len(files_l)} file, ukuran gambar {size}")
    if len(objpoints) < 10:
        print("[WARNING] Kurang dari 10 pasangan valid, hasil kalibrasi mungkin buruk.")

    # ---------- 1. kalibrasi tiap kamera ----------
    rmsL, K1, D1, rvL, tvL = cv2.calibrateCamera(objpoints, imgL, size, None, None)
    rmsR, K2, D2, rvR, tvR = cv2.calibrateCamera(objpoints, imgR, size, None, None)
    errL = per_view_errors(objpoints, imgL, rvL, tvL, K1, D1)
    errR = per_view_errors(objpoints, imgR, rvR, tvR, K2, D2)

    # ---------- 2. kalibrasi stereo ----------
    res = cv2.stereoCalibrate(objpoints, imgL, imgR, K1, D1, K2, D2, size,
                              criteria=CRITERIA, flags=cv2.CALIB_FIX_INTRINSIC)
    rmsS, K1, D1, K2, D2, R, T, E, F = res[:9]

    # ---------- 3. rektifikasi ----------
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)

    # bukti kuantitatif: selisih baris (y) titik yang sama setelah rektifikasi
    dy_all = []
    for cl, cr in zip(imgL, imgR):
        pl = cv2.undistortPoints(cl, K1, D1, R=R1, P=P1).reshape(-1, 2)
        pr = cv2.undistortPoints(cr, K2, D2, R=R2, P=P2).reshape(-1, 2)
        dy_all.append(np.abs(pl[:, 1] - pr[:, 1]))
    dy_all = np.concatenate(dy_all)

    baseline = float(np.linalg.norm(T))
    np.savez(C.PARAMS_FILE, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, E=E, F=F,
             R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, image_size=np.array(size))

    lines = [
        "=== HASIL KALIBRASI ===",
        f"Jumlah pasangan valid : {len(objpoints)}",
        f"Ukuran gambar         : {size}",
        f"RMS reproj kiri       : {rmsL:.4f} px",
        f"RMS reproj kanan      : {rmsR:.4f} px",
        f"RMS stereo            : {rmsS:.4f} px",
        f"Baseline              : {baseline:.3f} cm",
        f"Focal (rectified)     : {P1[0, 0]:.2f} px",
        f"Selisih baris setelah rektifikasi: mean {dy_all.mean():.3f} px, max {dy_all.max():.3f} px",
        "", "K1 =", str(K1), "D1 =", str(D1.ravel()),
        "K2 =", str(K2), "D2 =", str(D2.ravel()),
        "R =", str(R), "T (cm) =", str(T.ravel()),
        "", "Error per gambar (kiri / kanan) -> hapus gambar dengan error besar lalu kalibrasi ulang:",
    ]
    for n, a, b in zip(names, errL, errR):
        flag = "  <-- BESAR" if max(a, b) > 1.0 else ""
        lines.append(f"  {n}: {a:.3f} / {b:.3f}{flag}")
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(C.OUTPUT_DIR, "calib_report.txt"), "w") as f:
        f.write(report)

    # ---------- 4. gambar bukti rektifikasi ----------
    il = cv2.imread(os.path.join(C.CALIB_DIR, "left", names[0]))
    ir = cv2.imread(os.path.join(C.CALIB_DIR, "right", names[0]))
    m1 = cv2.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_16SC2)
    m2 = cv2.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_16SC2)
    rl = cv2.remap(il, m1[0], m1[1], cv2.INTER_LINEAR)
    rr = cv2.remap(ir, m2[0], m2[1], cv2.INTER_LINEAR)
    before = draw_hlines(cv2.hconcat([il, ir]), color=(0, 0, 255))
    after = draw_hlines(cv2.hconcat([rl, rr]))
    out = cv2.vconcat([before, after])
    cv2.imwrite(os.path.join(C.OUTPUT_DIR, "rectified_check.png"), out)
    print(f"\n[OK] Parameter disimpan ke {C.PARAMS_FILE}")
    print("[OK] Bukti rektifikasi: output/rectified_check.png (atas = sebelum, bawah = sesudah)")
    if not no_show:
        cv2.imshow("Atas: sebelum | Bawah: sesudah rektifikasi", fit_width(out, 1400))
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
