"""Trích đặc trưng 1 ảnh: kỹ thuật (nét, sáng, nhiễu, nghiêng), hash, embedding DINOv2,
ảnh thu nhỏ để so vùng, khuôn mặt (mắt/miệng/hướng đầu) và khung xương người."""
from __future__ import annotations

import base64
import math
import os
from datetime import datetime
from pathlib import Path

import cv2
import imagehash
import numpy as np

from ..imaging import to_8bit
from PIL import Image, ImageOps

from ..config import Settings
from . import models

# Khung xương: mũi, vai, khuỷu, cổ tay, hông, gối, cổ chân (chỉ số MediaPipe Pose)
POSE_POINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
# điểm phụ (lưu riêng "more"): mắt L/R, tai L/R, khoé miệng L/R, đầu ngón út/trỏ/cái L/R
POSE_MORE = [2, 5, 7, 8, 9, 10, 17, 18, 19, 20, 21, 22]
TINY = 64
FEATURE_VERSION = 11  # tăng khi đổi cách trích đặc trưng -> cache cũ tự bị bỏ


# ---------------------------------------------------------------- tiện ích mã hoá
def pack(a: np.ndarray, dtype) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def unpack(s: str, dtype, shape=None) -> np.ndarray:
    a = np.frombuffer(base64.b64decode(s), dtype=dtype)
    return a.reshape(shape) if shape else a


# ---------------------------------------------------------------- đọc ảnh
def load(path: str, max_side: int, shrink_to: int | None = None) -> tuple[Image.Image, dict]:
    im = Image.open(path)
    meta = {"timestamp": _exif_time(im) or os.path.getmtime(path),
            "file_size": os.path.getsize(path)}
    w0, h0 = im.size
    if im.getexif().get(274) in (5, 6, 7, 8):   # ảnh xoay 90 độ
        w0, h0 = h0, w0
    if im.format == "JPEG":
        # giải nén JPEG ở 1/2, 1/4, 1/8 kích thước ngay từ đầu (nhanh gấp nhiều lần với ảnh 24MP+)
        im.draft("RGB", (max_side, max_side))
    im = ImageOps.exif_transpose(im)
    im = to_8bit(im)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    im = im.convert("RGB")
    meta["width"], meta["height"] = w0, h0       # kích thước GỐC (để so độ phân giải)
    lim = shrink_to or max_side
    im.thumbnail((lim, lim), Image.Resampling.LANCZOS)
    return im, meta


def load_pair(path: str, max_side: int, face_side: int) -> tuple[Image.Image, Image.Image, dict]:
    """Ảnh độ phân giải cao (cắt mặt) + ảnh phân tích, chỉ giải mã 1 lần.
    Với JPEG lớn, draft() giải nén ở 1/2,1/4.. -> ảnh nhận được thường LỚN HƠN face_side
    (vd 6000px -> 3000px): giữ nguyên (tối đa HIRES_SIDE) để cắt mặt nét hơn, không tốn thêm."""
    full, meta = load(path, max(max_side, face_side), shrink_to=HIRES_SIDE)
    small = full.copy()
    small.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return full, small, meta


def _exif_time(im: Image.Image) -> float | None:
    try:
        exif = im.getexif()
        sub = exif.get_ifd(0x8769)
        raw = sub.get(36867) or exif.get(306)
        if not raw:
            return None
        t = datetime.strptime(str(raw).strip("\x00 "), "%Y:%m:%d %H:%M:%S").timestamp()
        ss = str(sub.get(37521) or "").strip("\x00 ")
        return t + (float("0." + ss) if ss.isdigit() else 0.0)
    except Exception:
        return None


# ---------------------------------------------------------------- chất lượng kỹ thuật
def sharpness(gray: np.ndarray) -> float:
    """Phương sai Laplacian chuẩn hoá theo tương phản (log). Không bị đánh lừa khi tăng sáng."""
    if gray.size < 64:
        return 0.0
    lap = cv2.Laplacian(gray, cv2.CV_64F).var()
    return float(math.log1p(1000.0 * lap / (gray.astype(np.float64).var() + 1.0)))


def subject_sharpness(gray: np.ndarray, n: int = 4) -> float:
    """Độ nét vùng chủ thể: trung bình 3 ô nét nhất trong lưới n x n.
    Ảnh xoá phông vẫn được chấm theo phần được lấy nét, không bị kéo xuống bởi hậu cảnh mờ."""
    H, W = gray.shape
    vals = [math.log1p(cv2.Laplacian(gray[i * H // n:(i + 1) * H // n, j * W // n:(j + 1) * W // n],
                                     cv2.CV_64F).var())
            for i in range(n) for j in range(n)]
    return float(np.mean(sorted(vals)[-3:]))


def exposure(gray: np.ndarray) -> dict:
    clip_hi = float((gray >= 250).mean())
    clip_lo = float((gray <= 5).mean())
    mean = float(gray.mean() / 255.0)
    # "exposure": điểm mềm để SO SÁNH các tấm trong cùng loạt (không phạt ảnh chủ ý tối/sáng nhẹ).
    score = 1.0 - min(1.0, 5 * max(0.0, clip_hi - 0.01) + 1.5 * max(0.0, clip_lo - 0.15)
                      + 2 * max(0.0, abs(mean - 0.45) - 0.25))
    # "exposure_abs": điểm chặt để BÁO ẢNH LẺ phơi sáng hỏng (UC5). Hiệu chỉnh trên SPAQ (3000 ảnh điện thoại
    # có người chấm độ sáng): ảnh thiếu sáng thường TỐI ĐỀU (~0.23) chứ không đen kịt; một mảng trời cháy nhỏ
    # người chấm vẫn cho là ổn. Ngưỡng 0.35: bắt 55% ảnh phơi sáng kém (cũ 33%), báo nhầm 0.7% (cũ 4.8%).
    strict = 1.0 - min(1.0, 2 * max(0.0, clip_hi - 0.08) + 1.5 * max(0.0, clip_lo - 0.15)
                       + 4 * max(0.0, 0.30 - mean) + 4 * max(0.0, mean - 0.72))
    return {"brightness": round(mean, 4), "clip_hi": round(clip_hi, 4),
            "clip_lo": round(clip_lo, 4), "exposure": round(max(0.0, score), 4),
            "exposure_abs": round(max(0.0, strict), 4)}


def noise(gray: np.ndarray) -> float:
    """Ước lượng độ lệch chuẩn nhiễu ở vùng phẳng (Immerkær-style, đơn giản hoá)."""
    g = gray.astype(np.float32)
    resid = g - cv2.medianBlur(gray, 3).astype(np.float32)
    grad = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    flat = grad < np.percentile(grad, 30)
    return float(resid[flat].std()) if flat.any() else 0.0


def horizon_tilt(gray: np.ndarray) -> float:
    """Góc nghiêng (độ) của các đường gần-ngang dài nhất; 0 nếu không tìm thấy."""
    edges = cv2.Canny(gray, 60, 160)
    W = gray.shape[1]
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, 120, minLineLength=W // 3, maxLineGap=12)
    if lines is None:
        return 0.0
    angs = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4).tolist():
        a = math.degrees(math.atan2(y2 - y1, x2 - x1))
        a = (a + 90) % 180 - 90
        if abs(a) < 12:
            angs.append((math.hypot(x2 - x1, y2 - y1), a))
    if not angs:
        return 0.0
    angs.sort(reverse=True)
    return float(np.median([a for _, a in angs[:3]]))


# ---------------------------------------------------------------- người
def _yaw_pitch(matrix) -> tuple[float, float]:
    R = np.asarray(matrix)[:3, :3]
    yaw = math.degrees(math.atan2(-R[2, 0], math.hypot(R[0, 0], R[1, 0])))
    pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    return yaw, pitch


CROP = 256


def _landmark_face(crop_rgb: np.ndarray):
    """Face Landmarker trên 1 vùng mặt đã cắt -> (blendshapes dict, yaw, pitch) hoặc None."""
    import mediapipe as mp
    res = models.face().detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                        data=np.ascontiguousarray(crop_rgb)))
    if not res.face_blendshapes:
        return None
    b = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
    mats = res.facial_transformation_matrixes
    yaw, pitch = _yaw_pitch(mats[0]) if mats else (0.0, 0.0)
    geo = _eye_geometry(res.face_landmarks[0], crop_rgb) if res.face_landmarks else None
    return b, yaw, pitch, geo


# lưới 478 điểm: (góc ngoài, góc trong, mí trên, mí dưới) mỗi mắt; tâm mống mắt 468 / 473
_EYE_L = (33, 133, 159, 145)
_EYE_R = (362, 263, 386, 374)


def _eye_geometry(lm, crop_rgb: np.ndarray) -> dict:
    """Số đo hình học của mắt (không phụ thuộc mô hình blendshape):
    - gap: khe mí (trên-dưới) / bề ngang mắt, từng mắt (mở ~0.25-0.35, nhắm < ~0.1);
    - eye_sharp / face_sharp: độ nét (Laplacian) đo trên ảnh mặt đã đưa về CÙNG cỡ (256 px)
      -> so được giữa mặt to và mặt nhỏ, ở vùng mắt riêng (lấy nét trượt khỏi mắt)."""
    P = np.array([[p.x, p.y] for p in lm], dtype=np.float32)
    out = {}
    for name, (o, i, t, b) in (("l", _EYE_L), ("r", _EYE_R)):
        w = float(np.linalg.norm(P[o] - P[i]))
        out["gap_" + name] = round(float(np.linalg.norm(P[t] - P[b])) / w, 4) if w > 1e-4 else 0.0
    g = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    H, W = g.shape
    lap = cv2.Laplacian(g, cv2.CV_32F)
    def region(idx, pad):
        x0, y0 = (P[list(idx)].min(0) - pad) * (W, H)
        x1, y1 = (P[list(idx)].max(0) + pad) * (W, H)
        r = lap[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)]
        base = g[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)]
        # chuẩn hoá theo độ tương phản để mặt tối / mặt sáng so được với nhau
        return float(np.log1p(r.var() / (base.std() + 8.0))) if r.size > 16 else 0.0
    out["eye_sharp"] = round(max(region(_EYE_L, 0.02), region(_EYE_R, 0.02)), 4)
    out["face_sharp"] = round(region(range(len(P)), 0.0), 4)
    return out


SMALL_FACE_PX = 70   # mặt nhỏ hơn mức này (ở ảnh face_size) -> đọc lại ảnh ở độ phân giải cao hơn
HIRES_SIDE = 4096


def faces(rgb: np.ndarray, full_rgb: np.ndarray, hires=None) -> list[dict]:
    """1) YuNet dò mặt trên ảnh phân tích (bắt được cả mặt nhỏ trong ảnh nhóm);
    2) cắt từng mặt ở độ phân giải cao (full_rgb) rồi đưa vào Face Landmarker để đọc
       mắt / miệng / hướng đầu. Chỉ giữ các mặt "chính" (>= 25% diện tích mặt lớn nhất)."""
    H, W = rgb.shape[:2]
    det = models.yunet()
    det.setInputSize((W, H))
    _, found = det.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if found is None:
        return []
    FH, FW = full_rgb.shape[:2]
    sx = FW / W
    boxes = []
    for row in found:
        x, y, w, h = (float(v) for v in row[:4])
        if w * h / (W * H) < 0.0003:
            continue
        boxes.append((x, y, w, h, row))
    if not boxes:
        return []
    big = max(w * h for _, _, w, h, _ in boxes)
    boxes = [bx for bx in boxes if bx[2] * bx[3] >= 0.25 * big]
    # ảnh nhóm mặt nhỏ: giải nén lại ở độ phân giải cao hơn CHỈ khi cần (giữ tốc độ cho ảnh chân dung)
    if hires is not None and min(max(b[2], b[3]) * sx for b in boxes) < SMALL_FACE_PX:
        big_rgb = hires()
        if big_rgb is not None and big_rgb.shape[1] > FW * 1.3:
            full_rgb = big_rgb
            FH, FW = full_rgb.shape[:2]
            sx = FW / W
    full_gray = cv2.cvtColor(full_rgb, cv2.COLOR_RGB2GRAY)
    full_bgr = np.ascontiguousarray(full_rgb[:, :, ::-1])
    out = []
    for x, y, w, h, row in boxes:
        cx, cy, side = (x + w / 2) * sx, (y + h / 2) * sx, 2.0 * max(w, h) * sx
        x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        x1, y1 = int(min(FW, cx + side / 2)), int(min(FH, cy + side / 2))
        crop = cv2.resize(full_rgb[y0:y1, x0:x1], (CROP, CROP), interpolation=cv2.INTER_CUBIC)
        fx0, fy0 = int(x * sx), int(y * sx)
        face_gray = full_gray[max(0, fy0):fy0 + int(h * sx), max(0, fx0):fx0 + int(w * sx)]
        r = _landmark_face(crop)
        ident = None
        if max(w, h) * sx >= 40:      # nhận dạng người: so ai đứng ở vị trí này giữa các tấm
            try:
                rr = np.asarray(row, dtype=np.float32).copy()
                rr[:14] *= sx
                al = models.sface().alignCrop(full_bgr, rr)
                v = models.sface().feature(al).reshape(-1)
                ident = pack(v / (np.linalg.norm(v) + 1e-9), np.float16)
            except cv2.error:
                ident = None
        f = {
            "id": ident,
            "box": [round(x / W, 4), round(y / H, 4), round((x + w) / W, 4), round((y + h) / H, 4)],
            "center": [round((x + w / 2) / W, 4), round((y + h / 2) / H, 4)],
            "area": round(w * h / (W * H), 6),
            "px": int(max(w, h) * sx),            # cỡ mặt (pixel) ở ảnh độ phân giải cao
            "det_score": round(float(row[-1]), 3),
            "sharpness": round(sharpness(face_gray), 4),
            "analyzed": r is not None,
        }
        if r is not None:
            b, yaw, pitch, geo = r
            if geo:
                f.update(geo)
            look_away = max(b.get("eyeLookOutLeft", 0) + b.get("eyeLookInRight", 0),
                            b.get("eyeLookInLeft", 0) + b.get("eyeLookOutRight", 0),
                            b.get("eyeLookUpLeft", 0) + b.get("eyeLookUpRight", 0),
                            b.get("eyeLookDownLeft", 0) + b.get("eyeLookDownRight", 0)) / 2
            f.update({
                "eyes_open": round(1.0 - max(b.get("eyeBlinkLeft", 0), b.get("eyeBlinkRight", 0)), 4),
                "smile": round((b.get("mouthSmileLeft", 0) + b.get("mouthSmileRight", 0)) / 2, 4),
                "jaw_open": round(b.get("jawOpen", 0), 4),
                "mouth_odd": round(max(b.get("mouthPucker", 0), b.get("mouthFunnel", 0),
                                       abs(b.get("mouthLeft", 0) - b.get("mouthRight", 0))), 4),
                "look_away": round(float(look_away), 4),
                "yaw": round(yaw, 1), "pitch": round(pitch, 1),
            })
        else:  # không đọc được chi tiết (mặt quá nhỏ / nghiêng): trung tính, không tính lỗi biểu cảm
            f.update({"eyes_open": 1.0, "smile": 0.0, "jaw_open": 0.0, "mouth_odd": 0.0,
                      "look_away": 0.0, "yaw": 0.0, "pitch": 0.0})
        out.append(f)
    return out


def _pose_list(res, ox=0.0, oy=0.0, sx=1.0, sy=1.0) -> list[dict]:
    out = []
    for lms in res.pose_landmarks:
        pts = [[round(ox + lms[i].x * sx, 4), round(oy + lms[i].y * sy, 4), round(lms[i].visibility or 0.0, 3)]
               for i in POSE_POINTS]
        vis = [p for p in pts if p[2] > 0.5]
        if len(vis) < 4:
            continue
        xs, ys = [p[0] for p in vis], [p[1] for p in vis]
        more = [[round(ox + lms[i].x * sx, 4), round(oy + lms[i].y * sy, 4), round(lms[i].visibility or 0.0, 3)]
                for i in POSE_MORE]
        out.append({"points": pts, "more": more, "box": [min(xs), min(ys), max(xs), max(ys)]})
    return out


MAX_PERSON_CROPS = 10


def poses(rgb: np.ndarray, face_list: list[dict] | None = None) -> list[dict]:
    """Khung xương cả ảnh; rồi với mỗi mặt chưa có khung xương (ảnh đông người, model chỉ bắt được
    vài người), chạy lại trên vùng thân bên dưới mặt đó -> đo được cử chỉ (giơ tay, quỳ, cúi lạy)."""
    import mediapipe as mp
    H, W = rgb.shape[:2]
    res = models.pose().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    out = _pose_list(res)
    for f in sorted(face_list or [], key=lambda f: -f["area"])[:MAX_PERSON_CROPS]:
        x0, y0, x1, y1 = f["box"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        s = max((x1 - x0) * W, (y1 - y0) * H)           # cỡ mặt (pixel ảnh phân tích)
        if s < 16:
            continue
        tol = 0.7 * s / W
        if any(abs(p["points"][0][0] - cx) < tol and abs(p["points"][0][1] - cy) < tol * W / H
               for p in out if p["points"][0][2] > 0.3):
            continue
        px0, px1 = int(max(0, cx * W - 2.3 * s)), int(min(W, cx * W + 2.3 * s))
        py0, py1 = int(max(0, cy * H - 1.3 * s)), int(min(H, cy * H + 7.5 * s))
        if px1 - px0 < 32 or py1 - py0 < 32:
            continue
        crop = np.ascontiguousarray(rgb[py0:py1, px0:px1])
        r = models.pose().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
        cands = _pose_list(r, px0 / W, py0 / H, (px1 - px0) / W, (py1 - py0) / H)
        cands = [p for p in cands if abs(p["points"][0][0] - cx) < tol and abs(p["points"][0][1] - cy) < tol * W / H]
        if cands:
            best = min(cands, key=lambda p: abs(p["points"][0][0] - cx) + abs(p["points"][0][1] - cy))
            best["from_face"] = True
            out.append(best)
    return out


_PCA = None


def _pca():
    """Phép chiếu 384 -> 64 chiều cho patch token DINOv2 (học 1 lần trên ảnh công khai UKBench)."""
    global _PCA
    if _PCA is None:
        d = np.load(Path(__file__).resolve().parents[1] / "data" / "dino_pca64.npz")
        _PCA = (d["mean"].astype(np.float32), d["proj"].astype(np.float32))
    return _PCA


def embed(im: Image.Image, tokens: bool = False):
    """Vector toàn ảnh (CLS) và, nếu cần, 256 patch token 16x16 rút còn 64 chiều (float16)."""
    import torch
    proc, model = models.dino()
    with torch.no_grad():
        out = model(**proc(images=im, return_tensors="pt"))
    v = out.pooler_output[0].numpy()
    v = v / (np.linalg.norm(v) + 1e-9)
    if not tokens:
        return v
    mu, P = _pca()
    return v, ((out.last_hidden_state[0, 1:].numpy() - mu) @ P).astype(np.float16)


ORB_KP = 1000


def keypoints(gray: np.ndarray):
    """Điểm đặc trưng ORB (vị trí chia cạnh dài, float16) + mô tả 32 byte — để so khớp hình học
    2 ảnh (cùng phông/chỗ đứng? zoom bao nhiêu?) khi gom nhóm."""
    orb = cv2.ORB_create(ORB_KP, fastThreshold=10)
    k, d = orb.detectAndCompute(gray, None)
    if not k or d is None:
        return np.zeros((0, 2), np.float16), np.zeros((0, 32), np.uint8)
    xy = (np.float32([x.pt for x in k]) / max(gray.shape)).astype(np.float16)
    return xy, d


def _hires(path: str, meta: dict, face_size: int):
    if max(meta["width"], meta["height"]) <= face_size * 1.3:
        return None
    im, _ = load(path, HIRES_SIDE)
    return np.ascontiguousarray(np.asarray(im))


# ---------------------------------------------------------------- tổng hợp
def extract(path: str, settings: Settings) -> dict:
    full, im, meta = load_pair(path, settings.analysis_size, settings.face_size)
    rgb = np.ascontiguousarray(np.asarray(im))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    tiny = cv2.resize(gray, (TINY, TINY), interpolation=cv2.INTER_AREA)
    face_list = faces(rgb, np.ascontiguousarray(np.asarray(full)),
                      hires=lambda: _hires(path, meta, settings.face_size))
    emb, tok = embed(im, tokens=True)
    kxy, kd = keypoints(gray)
    return {
        "faces": face_list,
        "poses": poses(rgb, face_list),
        "path": str(Path(path)),
        **meta,
        "aspect": round(meta["width"] / meta["height"], 3),
        "sharpness": round(sharpness(gray), 4),
        "subject_sharpness": round(subject_sharpness(gray), 4),
        **exposure(gray),
        "noise": round(noise(gray), 4),
        "tilt": round(horizon_tilt(gray), 2),
        "phash": str(imagehash.phash(im)),
        "dhash": str(imagehash.dhash(im)),
        "tiny": pack(tiny, np.uint8),
        "emb": pack(emb, np.float16),
        # dữ liệu lớn (patch token + điểm ORB): pipeline cất ra file riêng, không vào features.json
        "_geo": {"tok": tok, "kxy": kxy, "kd": kd},
    }
