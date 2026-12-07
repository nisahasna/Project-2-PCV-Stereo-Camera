"""Fungsi-fungsi bantu yang dipakai bersama oleh semua script."""
import threading
import time

import cv2
import numpy as np

import config as C


# ----------------------------------------------------------------- kamera
_BACKENDS = {"dshow": getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY),
             "msmf": getattr(cv2, "CAP_MSMF", cv2.CAP_ANY),
             "any": cv2.CAP_ANY}


class CameraStream:
    """Membaca kamera di thread terpisah -> program tidak ikut macet menunggu kamera,
    dan selalu dapat frame TERBARU (buffer lama dibuang)."""

    def __init__(self, index, width, height):
        self.index = index
        self.cap = cv2.VideoCapture(index, _BACKENDS.get(C.CAMERA_BACKEND, cv2.CAP_ANY))
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Kamera index {index} tidak bisa dibuka")
        if C.CAMERA_FOURCC:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*C.CAMERA_FOURCC))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if C.CAMERA_FPS:
            self.cap.set(cv2.CAP_PROP_FPS, C.CAMERA_FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        print(f"[INFO] Kamera {index} dibuka: {w}x{h} @ {fps:.0f} fps (backend {C.CAMERA_BACKEND})")

        self.frame, self.frame_id, self.running = None, 0, True
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            with self.cond:
                self.frame = frame
                self.frame_id += 1
                self.cond.notify_all()

    def read(self, last_id=-1, timeout=2.0):
        """Tunggu frame yang lebih baru dari last_id. Return (ok, frame, id)."""
        with self.cond:
            self.cond.wait_for(lambda: self.frame_id != last_id and self.frame is not None,
                               timeout=timeout)
            if self.frame is None:
                return False, None, last_id
            return True, self.frame.copy(), self.frame_id

    def release(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


def open_camera():
    if C.CAMERA_MODE == "sbs":
        cams = [CameraStream(C.CAM_INDEX, C.FRAME_WIDTH, C.FRAME_HEIGHT)]
    else:
        cams = [CameraStream(C.CAM_INDEX_LEFT, C.FRAME_WIDTH, C.FRAME_HEIGHT),
                CameraStream(C.CAM_INDEX_RIGHT, C.FRAME_WIDTH, C.FRAME_HEIGHT)]
    for c in cams:
        c.last_id = -1
    return cams


def split_sbs(frame, swap=False):
    half = frame.shape[1] // 2
    left, right = frame[:, :half], frame[:, half:2 * half]
    if swap:
        left, right = right, left
    return left, right


def read_camera(cams):
    """Baca 1 pasang frame (kiri, kanan) terbaru dari kamera live."""
    frames = []
    for c in cams:
        ok, frame, c.last_id = c.read(c.last_id)
        if not ok:
            print(f"[ERROR] Kamera {c.index} tidak mengirim gambar")
            return False, None, None
        frames.append(frame)
    if len(frames) == 1:
        left, right = split_sbs(frames[0], C.SWAP_LR)
        return True, left, right
    left, right = frames
    if left.shape != right.shape:   # jaga-jaga kalau resolusi kedua kamera beda
        right = cv2.resize(right, (left.shape[1], left.shape[0]))
    if C.SWAP_LR:
        left, right = right, left
    return True, left, right


def read_video(cap):
    """Video hasil 03_record_video.py selalu side-by-side & sudah benar urutannya."""
    ok, frame = cap.read()
    if not ok:
        return False, None, None
    left, right = split_sbs(frame, swap=False)
    return True, left, right


def release(cams):
    for c in cams:
        c.release()


# --------------------------------------------------------- parameter stereo
def load_params(path=C.PARAMS_FILE):
    data = np.load(path)
    p = {k: data[k] for k in data.files}
    size = tuple(int(v) for v in p["image_size"])
    p["size"] = size
    p["mapL1"], p["mapL2"] = cv2.initUndistortRectifyMap(
        p["K1"], p["D1"], p["R1"], p["P1"], size, cv2.CV_16SC2)
    p["mapR1"], p["mapR2"] = cv2.initUndistortRectifyMap(
        p["K2"], p["D2"], p["R2"], p["P2"], size, cv2.CV_16SC2)
    # focal length (pixel) & baseline (cm) setelah rektifikasi
    p["f"] = float(p["P1"][0, 0])
    p["B"] = abs(float(p["P2"][0, 3] / p["P2"][0, 0]))
    # Jika P2[0, 3] > 0 berarti saat kalibrasi kamera kiri & kanan tertukar;
    # rectify() otomatis menukar balik agar disparity selalu positif (x_kiri > x_kanan).
    p["swap_rect"] = float(p["P2"][0, 3]) > 0
    if p["swap_rect"]:
        print("[INFO] Terdeteksi kamera kiri/kanan tertukar saat kalibrasi -> otomatis dibalik saat rektifikasi.")
    return p


def rectify(p, left, right):
    size = p["size"]
    if (left.shape[1], left.shape[0]) != size:
        left = cv2.resize(left, size)
        right = cv2.resize(right, size)
    l_r = cv2.remap(left, p["mapL1"], p["mapL2"], cv2.INTER_LINEAR)
    r_r = cv2.remap(right, p["mapR1"], p["mapR2"], cv2.INTER_LINEAR)
    if p.get("swap_rect", False):
        return r_r, l_r
    return l_r, r_r


# -------------------------------------------------------------- tampilan
def draw_hlines(img, step=40, color=(0, 255, 0)):
    out = img.copy()
    for y in range(0, out.shape[0], step):
        cv2.line(out, (0, y), (out.shape[1] - 1, y), color, 1)
    return out


def fit_width(img, max_w=1600):
    if img.shape[1] <= max_w:
        return img
    s = max_w / img.shape[1]
    return cv2.resize(img, None, fx=s, fy=s)


class FPSCounter:
    def __init__(self, alpha=0.1):
        self.alpha, self.fps, self.t = alpha, 0.0, time.perf_counter()

    def tick(self):
        now = time.perf_counter()
        dt = now - self.t
        self.t = now
        if dt > 0:
            inst = 1.0 / dt
            self.fps = inst if self.fps == 0 else (1 - self.alpha) * self.fps + self.alpha * inst
        return self.fps


def put_text(img, text, org, color=(255, 255, 255), scale=0.55, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
