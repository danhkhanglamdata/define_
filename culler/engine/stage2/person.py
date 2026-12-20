"""Tầng 2 — đặc trưng ngoại hình người chính (SPEC §4.2).

person_feats(image_path, feat, subj, params) -> {
    "vecs":   [[384]]   DINO CLS trên crop người ĐỆM VUÔNG (không center-crop), L2-norm
    "colors": [[192]]   histogram HSV 12x4x4 dải áo (20–55% cao × 25–75% ngang), tổng = 1
    "body_sharp": float|None   độ nét vùng thân người chính đầu tiên (chỉ khi subj["body_only"])
    "lab":    [L, a, b] màu trung bình toàn ảnh (Lab, thang 0..1) — phụ, cho phase.py
}
Tối đa MAX_MAIN_PEOPLE người theo thứ tự subj["people"].

Đọc điểm ảnh là việc DUY NHẤT của module này cần đường dẫn; đường dẫn không đi vào kết quả.
compute_person_feats chạy song song (ProcessPool spawn, mỗi tiến trình nạp DINO một lần) và cache
`<cache_dir>/person.npz` theo id nội dung + STAGE2_FEATURE_VERSION + tham số chọn người.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .ids import STAGE2_FEATURE_VERSION

LONG_SIDE = 1600
DINO_SIDE = 224
HIST_BINS = (12, 4, 4)
N_COLOR = HIST_BINS[0] * HIST_BINS[1] * HIST_BINS[2]
_PAD_RGB = (124, 116, 104)      # trung bình ImageNet: phần đệm ≈ 0 sau chuẩn hoá
_SUBJ_KEYS = ("CENTER_X", "FACE_MIN_PX", "MAIN_FACE_RATIO_PICK", "MAIN_FACE_RATIO_KEEP", "MAX_MAIN_PEOPLE")


# ---------------------------------------------------------------- đọc ảnh
def _load_rgb(path) -> np.ndarray:
    from PIL import Image, ImageOps
    from ..features import to_8bit
    im = Image.open(path)
    if im.format == "JPEG":
        im.draft("RGB", (LONG_SIDE, LONG_SIDE))
    im = ImageOps.exif_transpose(im)
    im = to_8bit(im)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    im = im.convert("RGB")
    im.thumbnail((LONG_SIDE, LONG_SIDE), Image.Resampling.LANCZOS)
    return np.ascontiguousarray(np.asarray(im))


def _crop(rgb: np.ndarray, box) -> np.ndarray | None:
    h, w = rgb.shape[:2]
    x0, y0 = int(math.floor(max(0.0, box[0]) * w)), int(math.floor(max(0.0, box[1]) * h))
    x1, y1 = int(math.ceil(min(1.0, box[2]) * w)), int(math.ceil(min(1.0, box[3]) * h))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return rgb[y0:y1, x0:x1]


def _pad_square(crop: np.ndarray) -> np.ndarray:
    import cv2
    h, w = crop.shape[:2]
    s = max(h, w)
    out = np.empty((s, s, 3), np.uint8)
    out[:] = _PAD_RGB
    y, x = (s - h) // 2, (s - w) // 2
    out[y:y + h, x:x + w] = crop
    interp = cv2.INTER_AREA if s > DINO_SIDE else cv2.INTER_CUBIC
    return cv2.resize(out, (DINO_SIDE, DINO_SIDE), interpolation=interp)


def _dino_vecs(squares: list[np.ndarray]) -> list[np.ndarray]:
    if not squares:
        return []
    import torch
    from .. import models
    proc, model = models.dino()
    with torch.no_grad():
        inp = proc(images=squares, return_tensors="pt", do_resize=False, do_center_crop=False)
        out = model(**inp)
    v = out.pooler_output.numpy().astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    return list(v)


def _shirt_hist(crop: np.ndarray) -> np.ndarray:
    import cv2
    h, w = crop.shape[:2]
    band = crop[int(0.20 * h):max(int(0.20 * h) + 1, int(0.55 * h)),
                int(0.25 * w):max(int(0.25 * w) + 1, int(0.75 * w))]
    hsv = cv2.cvtColor(np.ascontiguousarray(band), cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(HIST_BINS), [0, 180, 0, 256, 0, 256])
    hist = hist.astype(np.float64).ravel()
    s = hist.sum()
    return (hist / s if s > 0 else hist).astype(np.float32)


def _sharp(crop: np.ndarray) -> float:
    import cv2
    from ..features import sharpness
    gray = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_RGB2GRAY)
    m = max(gray.shape)
    if m > 512:   # thang ổn định giữa các cỡ crop
        f = 512.0 / m
        gray = cv2.resize(gray, (max(1, int(gray.shape[1] * f)), max(1, int(gray.shape[0] * f))),
                          interpolation=cv2.INTER_AREA)
    return round(sharpness(gray), 4)


def _lab_mean(rgb: np.ndarray) -> list[float]:
    import cv2
    small = cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64).mean(0) / 255.0
    return [round(float(x), 5) for x in lab]


def person_feats(image_path, feat: dict, subj: dict, params: dict | None = None) -> dict:
    """Đặc trưng ngoại hình của tối đa MAX_MAIN_PEOPLE người chính (thứ tự subj["people"])."""
    kmax = int((params or {}).get("MAX_MAIN_PEOPLE", 2))
    rgb = _load_rgb(image_path)
    crops = []
    for person in subj.get("people", [])[:kmax]:
        c = _crop(rgb, person["box"])
        if c is not None:
            crops.append(c)
    vecs = _dino_vecs([_pad_square(c) for c in crops])
    colors = [_shirt_hist(c) for c in crops]
    body_sharp = _sharp(crops[0]) if (subj.get("body_only") and crops) else None
    return {"vecs": [v.tolist() for v in vecs], "colors": [c.tolist() for c in colors],
            "body_sharp": body_sharp, "lab": _lab_mean(rgb)}


# ---------------------------------------------------------------- song song + cache
def _init_dino(threads: int = 1) -> None:
    import torch
    torch.set_num_threads(threads)
    from transformers import AutoImageProcessor, AutoModel
    from ...config import DINO_MODEL
    from .. import models
    models._dino = (AutoImageProcessor.from_pretrained(DINO_MODEL),
                    AutoModel.from_pretrained(DINO_MODEL).eval())


def _job(cid, path, feat, subj, params):
    t = time.perf_counter()
    try:
        pf = person_feats(path, feat, subj, params)
    except Exception as e:     # ảnh hỏng: không có đặc trưng người, không chặn cả lô
        pf = {"vecs": [], "colors": [], "body_sharp": None, "lab": None, "error": str(e)[:200]}
    return cid, pf, time.perf_counter() - t


def cache_key(cid: str, params: dict | None) -> str:
    sub = {k: (params or {}).get(k) for k in _SUBJ_KEYS}
    h = hashlib.sha1(json.dumps(sub, sort_keys=True).encode()).hexdigest()[:8]
    return f"{cid}|{STAGE2_FEATURE_VERSION}|{h}"


def _load_cache(f: Path) -> dict:
    try:
        d = np.load(f, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        out = {}
        for key, m in meta.items():
            n = m["n"]
            out[key] = {"vecs": d["v_" + m["k"]][:n].tolist() if n else [],
                        "colors": d["c_" + m["k"]][:n].tolist() if n else [],
                        "body_sharp": m["body_sharp"], "lab": m["lab"]}
        return out
    except (OSError, KeyError, ValueError):
        return {}


def _save_cache(f: Path, cache: dict) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    meta, arrs = {}, {}
    for i, key in enumerate(sorted(cache)):
        pf = cache[key]
        k = str(i)
        n = len(pf["vecs"])
        meta[key] = {"k": k, "n": n, "body_sharp": pf.get("body_sharp"), "lab": pf.get("lab")}
        if n:
            arrs["v_" + k] = np.asarray(pf["vecs"], np.float32)
            arrs["c_" + k] = np.asarray(pf["colors"], np.float32)
    tmp = f.with_name(f.name + ".tmp.npz")
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arrs)
    os.replace(tmp, f)


def compute_person_feats(items: list[dict], files: dict, cache_dir, workers: int | None = None,
                         progress=None, params: dict | None = None, subj: dict | None = None,
                         timings: dict | None = None) -> dict:
    """{id: person_feats}. Ảnh đã có trong cache không đọc lại. progress(done, total) nếu có.

    subj: {id: main_subjects} (nếu None thì tính tại chỗ). timings (dict) nhận "per_image" (s/ảnh,
    đo trong tiến trình con) và "wall" (s)."""
    from .subjects import main_subjects
    t0 = time.perf_counter()
    f = Path(cache_dir) / "person.npz"
    cache = _load_cache(f)
    out, todo = {}, []
    for it in items:
        key = cache_key(it["id"], params)
        if key in cache:
            out[it["id"]] = cache[key]
        elif it["id"] in files:
            s = subj[it["id"]] if subj and it["id"] in subj else main_subjects(it["feat"], params)
            todo.append((it["id"], str(files[it["id"]]), it["feat"], s, params))
    per = []
    if todo:
        n = workers or max(1, min(len(todo), (os.cpu_count() or 2)))
        done = 0
        with ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_dino, initargs=(1,)) as ex:
            futs = [ex.submit(_job, *a) for a in todo]
            for fu in as_completed(futs):
                cid, pf, dt = fu.result()
                per.append(dt)
                out[cid] = pf
                if "error" not in pf:
                    cache[cache_key(cid, params)] = pf
                done += 1
                if progress:
                    progress(done, len(todo))
        _save_cache(f, cache)
    if timings is not None:
        timings["per_image"] = float(np.mean(per)) if per else 0.0
        timings["n_computed"] = len(per)
        timings["wall"] = time.perf_counter() - t0
    return {it["id"]: out[it["id"]] for it in items if it["id"] in out}


# ---------------------------------------------------------------- so sánh (dùng ở pairs.py)
def bhattacharyya(p, q) -> float:
    """Hệ số Bhattacharyya (độ giống 0..1, 1 = trùng)."""
    return float(np.sqrt(np.asarray(p, np.float64) * np.asarray(q, np.float64)).sum())
