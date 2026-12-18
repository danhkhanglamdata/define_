"""Tải và khởi tạo model. Mỗi tiến trình worker nạp model 1 lần (init_worker)."""
from __future__ import annotations

import os
import urllib.request

from ..config import DINO_MODEL, MODEL_DIR, MODELS, Settings

_face = None
_pose = None
_dino = None
_yunet = None
_sface = None


def download_models() -> None:
    """Gọi 1 lần ở tiến trình cha trước khi tạo pool (tránh nhiều worker cùng tải)."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in MODELS.values():
        dst = MODEL_DIR / fname
        if not dst.exists():
            tmp = dst.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dst)
    from transformers import AutoImageProcessor, AutoModel
    AutoImageProcessor.from_pretrained(DINO_MODEL)
    AutoModel.from_pretrained(DINO_MODEL)


def init_worker(settings: Settings | None = None, threads: int = 1) -> None:
    global _face, _pose, _dino, _yunet, _sface
    import torch
    torch.set_num_threads(threads)
    from mediapipe.tasks.python import BaseOptions, vision

    def opts(name):
        # đọc bytes thay vì đường dẫn: tránh lỗi đường dẫn có dấu tiếng Việt trên Windows
        return BaseOptions(model_asset_buffer=(MODEL_DIR / MODELS[name][0]).read_bytes())

    _face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=opts("face"), output_face_blendshapes=True,
        output_facial_transformation_matrixes=True, num_faces=1,
        min_face_detection_confidence=0.3))   # chạy trên từng vùng mặt đã cắt
    import cv2
    import numpy as np
    # nạp từ bộ nhớ: OpenCV trên Windows không mở được đường dẫn có dấu (C:\Users\Nguyễn\...)
    yn = MODEL_DIR / MODELS["yunet"][0]
    sf = MODEL_DIR / MODELS["sface"][0]
    empty = np.array([], np.uint8)
    try:
        _yunet = cv2.FaceDetectorYN.create("onnx", np.frombuffer(yn.read_bytes(), np.uint8), empty,
                                           (320, 320), 0.6, 0.3, 5000)
        _sface = cv2.FaceRecognizerSF.create("onnx", np.frombuffer(sf.read_bytes(), np.uint8), empty)
    except (cv2.error, TypeError):     # OpenCV cũ không có bản nạp từ bộ nhớ
        _yunet = cv2.FaceDetectorYN.create(str(yn), "", (320, 320), 0.6, 0.3, 5000)
        _sface = cv2.FaceRecognizerSF.create(str(sf), "")
    _pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=opts("pose"), num_poses=8, min_pose_detection_confidence=0.5))
    from transformers import AutoImageProcessor, AutoModel
    _dino = (AutoImageProcessor.from_pretrained(DINO_MODEL),
             AutoModel.from_pretrained(DINO_MODEL).eval())


def face():
    if _face is None:
        init_worker()
    return _face


def yunet():
    if _yunet is None:
        init_worker()
    return _yunet


def sface():
    if _sface is None:
        init_worker()
    return _sface


def pose():
    if _pose is None:
        init_worker()
    return _pose


def dino():
    if _dino is None:
        init_worker()
    return _dino
