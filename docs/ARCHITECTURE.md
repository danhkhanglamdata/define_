# Kiến trúc & hợp đồng giao tiếp

```
culler/config.py          Settings, MODES, đường dẫn model           (Opus)
culler/engine/            THUẬT TOÁN                                  (Opus)
  models.py               tải model 1 lần (download_models()), khởi tạo theo tiến trình
  features.py             extract(path, settings) -> dict
  similarity.py           build_groups(feats, settings) -> list[dict]
  people.py               lỗi từng người, khớp người giữa các ảnh
  scoring.py              decide(members_feats, settings, weights) -> dict
  learn.py                record_choice / train / load_weights
culler/app/               ỨNG DỤNG                                    (Sonnet)
  pipeline.py             quét, cache, đa tiến trình, session
  export.py               xuất thư mục ảnh đã lọc
  server.py + templates/  web app (Flask)
  cli.py, culler/__main__.py
notebooks/colab.ipynb     chạy trên Colab                             (Haiku)
tests/                                                                (Haiku)
```

## API engine (app chỉ được dùng những hàm này)

```python
from culler.config import Settings, MODES, IMAGE_EXTS, HOME_DIR
from culler.engine import models, features, similarity, scoring, learn

models.download_models()                  # gọi 1 lần ở tiến trình cha TRƯỚC khi tạo pool
models.init_worker(settings)              # initializer của mỗi worker (nạp face/pose/DINOv2)
feat = features.extract(path: str, settings) -> dict   # JSON-serializable; raise nếu ảnh hỏng
groups = similarity.build_groups(feats: list[dict], settings) -> list[dict]
#   mỗi group: {"members": [chỉ số trong feats], "similarity": float (min trong nhóm), "kind": "duplicate"|"similar"|"single"}
weights = learn.load_weights() -> dict      # theo category
d = scoring.decide([feats[i] for i in g["members"]], settings, weights) -> dict
#   use_case: "UC1"|"UC2"|"UC3"|"UC5"|"single"     (single = ảnh đơn không lỗi)
#   category: "people"|"scene"
#   rank: [int]  (chỉ số trong members, tốt -> kém), keep: int|None (đề xuất; None = đề xuất bỏ, chỉ với UC5)
#   scores: [float], faults: [[str]] (nhãn lỗi tiếng Việt từng ảnh), vectors: [[float]]
#   info: [{"sharpness": float, "exposure": float, "people": int, "eyes_open": float|None, "smile": float|None}]
#   need_review: bool (đã tính theo settings.mode), reasons: [str]
learn.record_choice(session_id, group_key: str, category, members: list[str], vectors, chosen: list[int])
learn.train() -> dict ; learn.load_weights() -> dict
```

## Quy tắc chung
- Đầu vào chỉ JPEG/PNG. KHÔNG BAO GIỜ sửa/xoá/di chuyển ảnh gốc.
- Đầu ra: 1 thư mục, mỗi nhóm 1 ảnh (chosen nếu user đã chọn, ngược lại keep). UC5: user có thể chọn "bỏ" (chosen = []).
- Chạy được trên Windows/macOS/Linux/Colab (multiprocessing spawn, đường dẫn tiếng Việt).
