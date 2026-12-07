"""
LANGKAH 6 - Program utama: ukur jarak, tinggi orang, dan ukuran objek dari VIDEO stereo.
Sekaligus menampilkan FPS dan membandingkan dengan metode SINGLE CAMERA.

Pemakaian:
  python 06_measure.py data/videos/stereo_xxx.avi
  python 06_measure.py data/videos/stereo_xxx.avi --no-display   (lebih cepat)
  python 06_measure.py camera        (LIVE langsung dari kamera stereo, untuk demo)
Kontrol: SPASI = pause, q = berhenti

Output:
  output/<nama>_result.mp4   video hasil anotasi (untuk demo & README)
  output/<nama>_log.csv      nilai tiap frame
  output/<nama>_eval.md      tabel evaluasi vs ukuran asli (copy ke README)

Prinsip:
  disparity d (pixel)  ->  Z = f * B / d             (jarak, cm)
  ukuran pixel s       ->  S = s * Z / f             (ukuran asli, cm)
  Single camera tidak punya d -> Z harus diasumsikan (ASSUMED_DISTANCE_CM).
"""
import argparse
import csv
import os
import time
from collections import deque

import cv2
import numpy as np

import config as C
from stereo_utils import (load_params, read_video, rectify, put_text, FPSCounter,
                          open_camera, read_camera, release)

K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
K7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def make_sgbm():
    bs = C.SGBM_BLOCK_SIZE
    return cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=C.SGBM_NUM_DISPARITIES, blockSize=bs,
        P1=8 * 3 * bs * bs, P2=32 * 3 * bs * bs, disp12MaxDiff=1,
        uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def largest_contour(mask, min_area):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    return c if cv2.contourArea(c) >= min_area else None


def center_contour(mask, min_area):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands = [c for c in cnts if cv2.contourArea(c) >= min_area]
    if not cands:
        return None
    cx_img = mask.shape[1] / 2.0
    return min(cands, key=lambda c: abs((cv2.boundingRect(c)[0] + cv2.boundingRect(c)[2] / 2.0) - cx_img))


def disparity_values(disp, mask):
    vals = disp[(mask > 0) & (disp > 0.5)]
    return vals if vals.size >= 30 else None


class Smoother:
    def __init__(self, n):
        self.n, self.buf = n, {}

    def __call__(self, key, value):
        q = self.buf.setdefault(key, deque(maxlen=self.n))
        if value is not None and np.isfinite(value):
            q.append(value)
        return float(np.median(q)) if q else None


def fmt(v, unit="cm"):
    return "-" if v is None else f"{v:.1f} {unit}"


# ------------------------------------------------------------ helper UI
FONT = cv2.FONT_HERSHEY_DUPLEX
COL_PERSON = (50, 175, 80)      # hijau formal
COL_OBJECT = (0, 165, 230)      # kuning-amber formal
COL_PANEL_BG = (246, 247, 249)  # latar putih keabuan (formal)
COL_HDR_BG = (228, 232, 238)    # latar header tabel
COL_BORDER = (190, 196, 204)    # garis batas tipis
COL_TEXT = (30, 34, 40)         # teks utama gelap
COL_MUTED = (95, 102, 112)      # teks keterangan


def draw_corners_box(img, x, y, w, h, color, corner=14):
    cv2.rectangle(img, (x, y), (x + w, y + h), color, 1, cv2.LINE_AA)
    c = min(corner, w // 3, h // 3)
    for (cx, cy, dx, dy) in [(x, y, 1, 1), (x + w, y, -1, 1),
                             (x, y + h, 1, -1), (x + w, y + h, -1, -1)]:
        cv2.line(img, (cx, cy), (cx + dx * c, cy), color, 2, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * c), color, 2, cv2.LINE_AA)


def draw_tag(img, text, x, y, bg_color, text_color=(255, 255, 255), scale=0.45):
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 1)
    pad = 4
    y1 = max(0, y - th - 2 * pad)
    y2 = y1 + th + 2 * pad
    x1 = max(0, min(x, img.shape[1] - tw - 2 * pad))
    x2 = min(img.shape[1], x1 + tw + 2 * pad)
    cv2.rectangle(img, (x1, y1), (x2, y2), bg_color, -1)
    cv2.putText(img, text, (x1 + pad, y2 - pad - 1), FONT, scale, text_color, 1, cv2.LINE_AA)


def draw_panel_badge(img, text, right_align=False):
    scale = 0.46
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 1)
    px, py = 8, 5
    x1 = img.shape[1] - tw - 2 * px - 8 if right_align else 8
    y1 = 8
    x2, y2 = x1 + tw + 2 * px, y1 + th + 2 * py
    sub = img[y1:y2, x1:x2]
    dark = np.full_like(sub, (24, 26, 30))
    img[y1:y2, x1:x2] = cv2.addWeighted(sub, 0.30, dark, 0.70, 0)
    cv2.putText(img, text, (x1 + px, y2 - py - 1), FONT, scale, (245, 245, 245), 1, cv2.LINE_AA)


def draw_table_col(canvas, x, y, w, h, title, rows_data):
    hdr_h = 26
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 255, 255), -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + hdr_h), COL_HDR_BG, -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), COL_BORDER, 1)
    cv2.line(canvas, (x, y + hdr_h), (x + w, y + hdr_h), COL_BORDER, 1)
    cv2.putText(canvas, title, (x + 10, y + 18), FONT, 0.45, COL_TEXT, 1, cv2.LINE_AA)
    for i, (label, val) in enumerate(rows_data):
        ry = y + hdr_h + 22 + i * 23
        cv2.putText(canvas, label, (x + 10, ry), FONT, 0.46, COL_MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, f":  {val}", (x + 125, ry), FONT, 0.48, COL_TEXT, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--seg", choices=["depth_bg", "depth_only"], default=None,
                    help="Mode segmentasi orang (default ikut config.py)")
    args = ap.parse_args()
    seg_mode = args.seg or C.PERSON_SEG_MODE

    p = load_params()
    s = C.PROC_SCALE
    f_s = p["f"] * s          # focal length pada resolusi proses
    B = p["B"]                # baseline (cm)
    print(f"[INFO] focal={p['f']:.1f}px baseline={B:.2f}cm scale={s}")

    live = args.video.lower() == "camera"
    if live:
        cams = open_camera()
        read_frame = lambda: read_camera(cams)
        src_fps, total = 15, 0
        name = time.strftime("live_%Y%m%d_%H%M%S")
        print("[INFO] Mode LIVE: kosongkan area depan kamera ~3 detik untuk belajar background.")
    else:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise SystemExit(f"[ERROR] Tidak bisa membuka {args.video}")
        read_frame = lambda: read_video(cap)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        name = os.path.splitext(os.path.basename(args.video))[0]

    os.makedirs(C.OUTPUT_DIR, exist_ok=True)
    out_video = os.path.join(C.OUTPUT_DIR, f"{name}_result.mp4")
    out_csv = os.path.join(C.OUTPUT_DIR, f"{name}_log.csv")
    out_md = os.path.join(C.OUTPUT_DIR, f"{name}_eval.md")

    sgbm = make_sgbm()
    d_min = f_s * B / C.PERSON_MAX_DIST_CM
    d_max = f_s * B / C.PERSON_MIN_DIST_CM
    bg_buf, bg_disp = [], None
    smooth = Smoother(C.SMOOTH_WINDOW)
    fps_counter = FPSCounter()
    lower, upper = np.array(C.OBJECT_HSV_LOWER), np.array(C.OBJECT_HSV_UPPER)

    writer, rows, idx, paused = None, [], 0, False
    fields = ["frame", "fps", "person_dist", "person_height", "obj_dist", "obj_length",
              "obj_width", "obj_thickness", "mono_person_height", "mono_obj_length", "mono_obj_width"]

    while True:
        if paused:
            key = cv2.waitKey(30) & 0xFF
            if key == ord(" "):
                paused = False
            elif key == ord("q"):
                break
            continue
        ok, left, right = read_frame()
        if not ok:
            break

        # ---------- 1. rektifikasi + downscale ----------
        rl, rr = rectify(p, left, right)
        sl = cv2.resize(rl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        sr = cv2.resize(rr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        gl, gr = cv2.cvtColor(sl, cv2.COLOR_BGR2GRAY), cv2.cvtColor(sr, cv2.COLOR_BGR2GRAY)

        # ---------- 2. disparity ----------
        disp = sgbm.compute(gl, gr).astype(np.float32) / 16.0
        disp = cv2.medianBlur(disp, 5)

        # ---------- 3. segmentasi orang (berbasis kedalaman / disparity) ----------
        person_c = None
        if seg_mode == "depth_bg" and idx < C.BG_FRAMES:
            if idx % 2 == 0:
                bg_buf.append(disp.copy())
            if idx == C.BG_FRAMES - 1:
                bg_disp = np.median(bg_buf, axis=0)
                bg_buf.clear()
        else:
            in_range = (disp >= d_min) & (disp <= d_max)
            if seg_mode == "depth_bg" and bg_disp is not None:
                fg = (in_range & ((bg_disp <= 0.5) | (disp > bg_disp + C.DEPTH_BG_MARGIN))).astype(np.uint8) * 255
            else:
                fg = in_range.astype(np.uint8) * 255
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, K5)
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, K7, iterations=2)
            person_c = (largest_contour(fg, C.MIN_PERSON_AREA) if seg_mode == "depth_bg"
                        else center_contour(fg, C.MIN_PERSON_AREA))

        r = dict.fromkeys(fields)
        r["frame"] = idx
        obj_mask = np.zeros_like(gl)
        p_box, o_box = None, None

        if person_c is not None:
            person_mask = np.zeros_like(gl)
            cv2.drawContours(person_mask, [person_c], -1, 255, -1)
            px, py, pw, ph = cv2.boundingRect(person_c)

            # ---------- 4. segmentasi objek (warna HSV, di area dada/tangan orang) ----------
            hsv = cv2.cvtColor(sl, cv2.COLOR_BGR2HSV)
            cmask = cv2.inRange(hsv, lower, upper)
            roi = np.zeros_like(gl)
            m = int(0.15 * pw)
            y1 = max(0, py + int(0.15 * ph))
            y2 = min(gl.shape[0], py + int(0.62 * ph))
            roi[y1:y2, max(0, px - m):px + pw + m] = 255
            cmask = cv2.bitwise_and(cmask, roi)
            cmask = cv2.morphologyEx(cmask, cv2.MORPH_OPEN, K3)
            cmask = cv2.morphologyEx(cmask, cv2.MORPH_CLOSE, K5)
            obj_c = largest_contour(cmask, C.MIN_OBJECT_AREA)

            # ---------- 5. jarak & tinggi orang ----------
            core = cv2.erode(person_mask, K7, iterations=3)   # hindari tepi (disparity noise)
            if obj_c is not None:
                cv2.drawContours(obj_mask, [obj_c], -1, 255, -1)
                core = cv2.bitwise_and(core, cv2.bitwise_not(cv2.dilate(obj_mask, K7)))
            vals = disparity_values(disp, core)
            if vals is not None:
                z = f_s * B / float(np.median(vals))
                r["person_dist"] = z
                r["person_height"] = ph * z / f_s
            r["mono_person_height"] = ph * C.ASSUMED_DISTANCE_CM / f_s

            # ---------- 6. ukuran objek ----------
            if obj_c is not None:
                (cx, cy), (rw, rh), ang = cv2.minAreaRect(obj_c)
                lpx, wpx = max(rw, rh), min(rw, rh)
                ovals = disparity_values(disp, cv2.erode(obj_mask, K3))
                if ovals is not None:
                    zs = f_s * B / ovals
                    zo = float(np.median(zs))
                    r["obj_dist"] = zo
                    r["obj_length"] = lpx * zo / f_s
                    r["obj_width"] = wpx * zo / f_s
                    r["obj_thickness"] = float(np.percentile(zs, 90) - np.percentile(zs, 10))
                r["mono_obj_length"] = lpx * C.ASSUMED_DISTANCE_CM / f_s
                r["mono_obj_width"] = wpx * C.ASSUMED_DISTANCE_CM / f_s
                ox, oy, ow, oh = cv2.boundingRect(obj_c)
                o_box = (int(ox / s), int(oy / s), int(ow / s), int(oh / s))

            p_box = (int(px / s), int(py / s), int(pw / s), int(ph / s))

        fps = fps_counter.tick()
        r["fps"] = fps
        rows.append(r)

        # ---------- 7. tampilan (gambar anotasi di resolusi penuh agar tajam) ----------
        sm = {k: smooth(k, r[k]) for k in fields[2:]}
        vis = rl.copy()
        if p_box is not None:
            bx, by, bw, bh = p_box
            draw_corners_box(vis, bx, by, bw, bh, COL_PERSON, corner=16)
            draw_tag(vis, f"Subjek | T: {fmt(sm['person_height'])} | Z: {fmt(sm['person_dist'])}",
                     bx, by - 4, COL_PERSON)
        if o_box is not None:
            ox, oy, ow, oh = o_box
            draw_corners_box(vis, ox, oy, ow, oh, COL_OBJECT, corner=10)
            draw_tag(vis, f"Objek | {fmt(sm['obj_length'], '')} x {fmt(sm['obj_width'])} | Z: {fmt(sm['obj_dist'])}",
                     ox, oy - 4, COL_OBJECT)

        dvis = cv2.applyColorMap(np.clip(disp * 255.0 / C.SGBM_NUM_DISPARITIES, 0, 255)
                                 .astype(np.uint8), cv2.COLORMAP_JET)
        dvis[disp <= 0.5] = 0
        dvis = cv2.resize(dvis, (vis.shape[1], vis.shape[0]), interpolation=cv2.INTER_NEAREST)

        # Samakan lebar tiap panel ke 640px (total 1280px)
        pw_out = 640
        ph_out = int(vis.shape[0] * (pw_out / vis.shape[1]))
        if vis.shape[1] != pw_out:
            vis = cv2.resize(vis, (pw_out, ph_out), interpolation=cv2.INTER_AREA)
            dvis = cv2.resize(dvis, (pw_out, ph_out), interpolation=cv2.INTER_NEAREST)
        draw_panel_badge(vis, "Kamera Kiri (Rectified)")
        draw_panel_badge(dvis, "Peta Disparity (StereoSGBM)")
        draw_panel_badge(dvis, f"FPS: {fps:.1f}", right_align=True)

        sep = np.full((ph_out, 2, 3), COL_BORDER, np.uint8)
        panel = cv2.hconcat([vis, sep, dvis])

        # Panel bawah: tabel ringkasan formal (latar terang, 3 kolom)
        W = panel.shape[1]
        info = np.full((122, W, 3), COL_PANEL_BG, np.uint8)
        cv2.line(info, (0, 0), (W, 0), COL_BORDER, 1)
        pad, gap = 12, 10
        cw = (W - 2 * pad - 2 * gap) // 3
        draw_table_col(info, pad, 10, cw, 82, "Subjek (Stereo Camera)", [
            ("Jarak", fmt(sm["person_dist"])),
            ("Tinggi", fmt(sm["person_height"])),
        ])
        draw_table_col(info, pad + cw + gap, 10, cw, 82, "Objek (Stereo Camera)", [
            ("Jarak", fmt(sm["obj_dist"])),
            ("P x L x T", f"{fmt(sm['obj_length'], '')} x {fmt(sm['obj_width'], '')} x {fmt(sm['obj_thickness'])}"),
        ])
        draw_table_col(info, pad + 2 * (cw + gap), 10, cw, 82,
                       f"Single Camera (Asumsi Z = {C.ASSUMED_DISTANCE_CM:.0f} cm)", [
            ("Tinggi Subjek", fmt(sm["mono_person_height"])),
            ("Objek (P x L)", f"{fmt(sm['mono_obj_length'], '')} x {fmt(sm['mono_obj_width'])}"),
        ])
        status = "  |  Belajar background..." if (seg_mode == "depth_bg" and idx < C.BG_FRAMES) else ""
        ftxt = f"Frame {idx}/{total}" if total else f"Frame {idx} (LIVE)"
        cv2.putText(info, f"{ftxt}   |   FPS: {fps:.1f}{status}", (pad, 112), FONT, 0.42, COL_MUTED, 1, cv2.LINE_AA)
        ctrl = "SPASI: Pause   |   Q: Keluar"
        (tw, _), _ = cv2.getTextSize(ctrl, FONT, 0.42, 1)
        cv2.putText(info, ctrl, (W - pad - tw, 112), FONT, 0.42, COL_MUTED, 1, cv2.LINE_AA)
        canvas = cv2.vconcat([panel, info])

        if writer is None:
            writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), src_fps,
                                     (canvas.shape[1], canvas.shape[0]))
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow(C.WINDOW_TITLE, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                paused = True
        idx += 1

    if live:
        release(cams)
    else:
        cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    with open(out_csv, "w", newline="") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # ---------- 8. evaluasi ----------
    def stat(key):
        v = np.array([x[key] for x in rows if x[key] is not None], dtype=float)
        return (float(np.median(v)), float(np.std(v))) if v.size else (None, None)

    gt = [("Jarak orang", "person_dist", C.GT_DISTANCE_CM),
          ("Tinggi orang", "person_height", C.GT_PERSON_HEIGHT_CM),
          ("Panjang objek", "obj_length", C.GT_OBJECT_LENGTH_CM),
          ("Lebar objek", "obj_width", C.GT_OBJECT_WIDTH_CM),
          ("Tebal objek", "obj_thickness", C.GT_OBJECT_THICKNESS_CM),
          ("Tinggi orang (single cam)", "mono_person_height", C.GT_PERSON_HEIGHT_CM),
          ("Panjang objek (single cam)", "mono_obj_length", C.GT_OBJECT_LENGTH_CM),
          ("Lebar objek (single cam)", "mono_obj_width", C.GT_OBJECT_WIDTH_CM)]
    fps_vals = [x["fps"] for x in rows[5:]] or [0]
    lines = [f"### Evaluasi: `{name}`", "",
             f"Rata-rata FPS pemrosesan: **{np.mean(fps_vals):.1f}**", "",
             "| Besaran | Asli (cm) | Program (median ± std) | Error abs (cm) | Error (%) |",
             "|---|---|---|---|---|"]
    for label, key, real in gt:
        med, sd = stat(key)
        if med is None:
            lines.append(f"| {label} | {real:.1f} | - | - | - |")
        else:
            e = abs(med - real)
            lines.append(f"| {label} | {real:.1f} | {med:.1f} ± {sd:.1f} | {e:.1f} | {100 * e / real:.1f}% |")
    md = "\n".join(lines)
    with open(out_md, "w") as fmd:
        fmd.write(md + "\n")
    print("\n" + md)
    print(f"\n[OK] Video: {out_video}\n[OK] Log  : {out_csv}\n[OK] Eval : {out_md}")


if __name__ == "__main__":
    main()
