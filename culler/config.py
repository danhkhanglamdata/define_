from dataclasses import dataclass
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
HOME_DIR = Path.home() / ".photo-culler"           # "trí nhớ": lựa chọn của user + trọng số đã học
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS = {
    "face": ("face_landmarker.task",
             "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"),
    "yunet": ("face_detection_yunet_2023mar.onnx",
              "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"),
    "sface": ("face_recognition_sface_2021dec.onnx",   # nhận dạng người (ai đứng ở đâu)
              "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"),
    "pose": ("pose_landmarker_lite.task",
             "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"),
}
DINO_MODEL = "facebook/dinov2-small"
MODES = ("auto", "balanced", "careful")   # Tự động / Cân bằng / Cẩn thận


@dataclass
class Settings:
    mode: str = "balanced"
    analysis_size: int = 1024
    face_size: int = 2048          # độ phân giải để cắt vùng mặt (mặt nhỏ trong ảnh nhóm)
    # ngưỡng độ giống (0..1), xem SPEC mục 3
    dup_threshold: float = 0.97
    similar_threshold: float = 0.85
    max_gap_seconds: float = 10.0  # cách nhau quá 10s = khoảnh khắc khác (đo trên ảnh cưới thật)
