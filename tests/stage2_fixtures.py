"""Dữ liệu TỔNG HỢP cho test tầng 2 — không dùng ảnh thật, không mô tả ảnh thật.

`make_album(n, seed, geo_dir=None)` dựng một "album" giả gồm các cảnh (chuỗi):
- mỗi cảnh có 0–2 người chính (danh tính SFace giả cố định theo người) và nền DINO riêng;
- ảnh trong cùng cảnh có emb gần nhau, cùng người có SFace gần nhau;
- vài cảnh không người; vài ảnh có người lạ sát mép, mặt to hơn người chính.
Mọi thứ tất định theo `seed`.

Trả về (records, truth):
    records = [(content_id, feat, geo_path|None, stage1_manual)]
              feat có "path" + "timestamp" + "mtime" + "file_size" (để test xoá/đổi)
    truth   = {content_id: {"scene": int, "people": [int], "edge": bool}}
"""
from __future__ import annotations

import base64
import hashlib
from pathlib import Path

import numpy as np


def pack(a: np.ndarray, dtype) -> str:
    """Giống culler.engine.features.pack (base64 của mảng liền)."""
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


# ---------------------------------------------------------------- dựng từng phần
def make_face(center=(0.5, 0.4), px=120, ident=None, *, width=4000, eyes=0.9, smile=0.5,
              yaw=0.0, face_sharp=5.0, eye_sharp=5.0, analyzed=True) -> dict:
    cx, cy = center
    half = px / width / 2
    f = {"box": [round(cx - half, 4), round(cy - half, 4), round(cx + half, 4), round(cy + half, 4)],
         "center": [cx, cy], "area": round((2 * half) ** 2, 5), "px": int(px), "det_score": 0.9,
         "sharpness": face_sharp, "analyzed": analyzed, "eyes_open": eyes, "smile": smile,
         "jaw_open": 0.0, "mouth_odd": 0.0, "look_away": 0.0, "yaw": yaw, "pitch": 0.0,
         "face_sharp": face_sharp, "eye_sharp": eye_sharp}
    if ident is not None:
        f["id"] = pack(_unit(np.asarray(ident, np.float32)), np.float16)
    return f


def make_pose(cx=0.5, top=0.25, height=0.7, vis=0.95) -> dict:
    """13 điểm theo POSE_POINTS tầng 1 (mũi, vai, khuỷu, cổ tay, hông, gối, cổ chân)."""
    h = height
    rel = [(0.0, 0.0),
           (-0.08, 0.12), (0.08, 0.12),
           (-0.11, 0.3), (0.11, 0.3),
           (-0.12, 0.45), (0.12, 0.45),
           (-0.06, 0.55), (0.06, 0.55),
           (-0.06, 0.78), (0.06, 0.78),
           (-0.06, 1.0), (0.06, 1.0)]
    pts = [[round(cx + dx * h, 4), round(top + dy * h, 4), vis] for dx, dy in rel]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return {"points": pts, "more": [], "box": [min(xs), min(ys), max(xs), max(ys)]}


def base_feat(rng: np.random.Generator, *, emb=None, faces=(), poses=(), width=4000, height=3000,
              path="/anh/a.jpg", timestamp=0.0, phash=None) -> dict:
    if emb is None:
        emb = _unit(rng.standard_normal(384).astype(np.float32))
    sharp = float(np.round(rng.uniform(2, 9), 3))
    return {
        "path": path, "timestamp": timestamp, "mtime": timestamp + 5.0, "file_size": int(rng.integers(1e6, 9e6)),
        "width": width, "height": height, "aspect": round(width / height, 3),
        "sharpness": sharp, "subject_sharpness": float(np.round(sharp * rng.uniform(0.8, 1.2), 3)),
        "brightness": float(np.round(rng.uniform(0.3, 0.6), 3)),
        "exposure": float(np.round(rng.uniform(0.5, 1.0), 3)),
        "exposure_abs": float(np.round(rng.uniform(0.0, 0.4), 3)),
        "clip_hi": float(np.round(rng.uniform(0, 0.02), 4)), "clip_lo": 0.0,
        "noise": float(np.round(rng.uniform(0.5, 2), 3)), "tilt": 0.0,
        "phash": phash or "".join(rng.choice(list("0123456789abcdef"), 16)),
        "dhash": "".join(rng.choice(list("0123456789abcdef"), 16)),
        "emb": pack(emb, np.float16),
        "faces": list(faces), "poses": list(poses),
    }


def write_tokens(path: Path, rng: np.random.Generator, base: np.ndarray | None = None, noise=0.3) -> str:
    tok = rng.standard_normal((256, 64)).astype(np.float32)
    if base is not None:
        tok = base + noise * tok
    np.savez(path, tok=tok.astype(np.float16))
    return str(path)


# ---------------------------------------------------------------- album giả
def make_album(n: int = 40, seed: int = 0, geo_dir: str | Path | None = None):
    rng = np.random.default_rng(seed)
    n_people = 5
    idents = [_unit(rng.standard_normal(128).astype(np.float32)) for _ in range(n_people)]
    n_scenes = max(2, n // 6)
    scenes = []
    for k in range(n_scenes):
        bg = _unit(rng.standard_normal(384).astype(np.float32))
        tok = rng.standard_normal((256, 64)).astype(np.float32)
        r = rng.random()
        if r < 0.15:
            ppl = []                                      # cảnh không người
        elif r < 0.6:
            ppl = [int(rng.integers(n_people))]
        else:
            ppl = sorted(int(x) for x in rng.choice(n_people, 2, replace=False))
        scenes.append({"bg": bg, "tok": tok, "people": ppl})
    stranger = _unit(rng.standard_normal(128).astype(np.float32))

    records, truth = [], {}
    t0 = 1_700_000_000.0
    for i in range(n):
        k = int(rng.integers(n_scenes)) if i >= n_scenes else i
        sc = scenes[k]
        emb = _unit(sc["bg"] + 0.25 * _unit(rng.standard_normal(384).astype(np.float32)))
        faces, poses = [], []
        npp = len(sc["people"])
        for j, pid in enumerate(sc["people"]):
            cx = 0.5 if npp == 1 else (0.38 if j == 0 else 0.62)
            cx = round(cx + float(rng.uniform(-0.03, 0.03)), 4)
            px = int(rng.integers(100, 160))
            ident = idents[pid] + 0.15 * _unit(rng.standard_normal(128).astype(np.float32))
            if rng.random() < 0.15:                       # quay lưng: chỉ còn thân
                poses.append(make_pose(cx=cx, top=0.3, height=0.6))
                continue
            faces.append(make_face((cx, 0.35), px, ident, eyes=float(np.round(rng.uniform(0, 1), 3)),
                                   smile=float(np.round(rng.uniform(0, 1), 3)),
                                   yaw=float(np.round(rng.uniform(-30, 30), 2))))
            poses.append(make_pose(cx=cx, top=0.33, height=0.6))
        edge = bool(npp and rng.random() < 0.12)
        if edge:                                          # người lạ sát mép, mặt to hơn
            big = max([f["px"] for f in faces], default=130)
            faces.append(make_face((0.04, 0.45), int(big * 1.3), stranger))
        path = f"/album/IMG_{i:04d}.jpg"
        ts = t0 + 10.0 * i + float(rng.uniform(0, 3))
        feat = base_feat(rng, emb=emb, faces=faces, poses=poses, path=path, timestamp=ts,
                         phash=None)
        if i % 9 == 4 and records:                        # vài phash trùng để thử phá hoà
            feat["phash"] = records[-1][1]["phash"]
        cid = hashlib.sha1(f"{seed}:{i}".encode()).hexdigest()[:20]
        geo = None
        if geo_dir is not None:
            geo = write_tokens(Path(geo_dir) / f"g{seed}_{i}.npz", rng, base=sc["tok"])
            feat["geo"] = Path(geo).name
        records.append((cid, feat, geo, bool(rng.random() < 0.1)))
        truth[cid] = {"scene": k, "people": list(sc["people"]), "edge": edge}
    return records, truth
