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

# Tầng 2 (Lọc thêm) — module & hợp đồng

Đặc tả: `docs/STAGE2_SPEC.md`; kế hoạch: `docs/STAGE2_PLAN.md`. Tầng 2 chỉ ĐỌC kết quả tầng 1 (`session.json`, `features.json`, `geo/`), không sửa tầng 1, không tăng `FEATURE_VERSION`.

```
culler/data/stage2_defaults.json   tham số (SPEC §10) + các khoá đã duyệt thêm; bản người dùng ~/.photo-culler/stage2.json
culler/engine/stage2/              THUẬT TOÁN (không biết giờ, tên file, đường dẫn, thứ tự file)
  ids.py         content_id (sha1 nội dung), strip_forbidden, tie_key (phash, id), rank01 (rankdata), load_params
  items.py       định dạng item chuẩn, ma trận CLS / t_cell, t_best
  subjects.py    main_subjects(feat) — người chính / người sát mép (một hàm dùng chung)       §5.1
  person.py      đặc trưng ngoại hình người (DINO trên crop đệm vuông, màu áo, nét thân, màu Lab), cache person.npz   §4.2
  phase.py       phase_labels — "pha" của buổi chụp (CLS + sáng + màu, Ward, silhouette)    §4.6
  pairs.py       đồ thị ứng viên (kNN), p_sub/p_seq theo luật đặt tay, cấm nối               §4.3
  structure.py   build_structure — chuỗi / nhóm nhỏ / người chính, weak_links, mảnh chuỗi   §4.4–4.5
  criteria.py    tiêu chí tuyệt đối từng ảnh + loại ảnh (người/nhóm/thân/cảnh)             §5.2–5.3
  score.py       evaluate — 2 ngữ cảnh (subgroup, album), cổng, hiệu chỉnh pha, q01        §5.4–5.6
  flags.py       fault / reject / tier R1-R2-R3                                            §5.7
  explain.py     lý do tiếng Việt; tên ảnh là token {#id}, app thay bằng render_names      §5.8
  select.py      rank_album — lazy greedy trên hàm phủ submodular (một hàm, hai cách dừng) §7.2–7.3
  filter.py      select_level — Lọc mạnh 3 mức, ảnh thay thế, hàng đợi "Cần bạn xem"       §6
  topn.py        rank_topn — Chọn N (lồng nhau), lý do, ghim/không lấy/đổi, consistency    §7
culler/app/
  stage2_io.py        load_inputs(folder) -> items (đã xoá giờ/đường dẫn, sắp theo id), files {id: path}, fingerprint
  stage2_pipeline.py  refine / topn / sửa tay / series_view; cache .culler/stage2/{base,core}.pkl; ghi session["stage2"]
  stage2_labels.py    gắn nhãn (L1–L5), sổ album, is_locked
  server.py           khối "# ---- tầng 2 (M5)" (/series, /api/refine, /api/topn, /api/series, …) và "# ---- gắn nhãn tầng 2 (M6)" (/label, /api/label)
  export.py           export(..., stage="1"|"filter"|"topn") — thư mục riêng <thư mục>_loc_manh / _top<N>
  cli.py              refine, topn, export --stage
culler/engine/learn.py  record_stage2 (bảng riêng s2_pairs; category s2_pair/s2_pick/s2_global/s2_set; không ghi album khoá)
tools/eval_stage2.py     chỉ số §12.3 + baseline + bootstrap;  tools/stage2_lockbox.py  sổ album khoá, chạy khoá 1 lần
```

Luồng (SPEC §3): `load_inputs` → `main_subjects` → `compute_person_feats` → `phase_labels` → `build_structure`
→ `evaluate` (gồm flags) → `select_level(level)` / `rank_topn(...)`. Bước nặng tính một lần và cache; đổi mức/đổi N chỉ chạy bước cuối (< 1 s).

Quy tắc bất biến (R1): engine chỉ nhận `items` sắp theo id nội dung; phá hoà bằng `tie_key`; hạng/phân vị bằng `rank01`; id cụm đặt tất định theo nội dung.
Kiểm ở mọi commit bằng `tests/test_stage2_invariance.py` (hoán vị, đổi tên, xoá/đổi giờ) và `tests/test_stage2_leak.py` (quét AST).
Test hồi quy trên album phát triển: `S2_D1_DIR=<thư mục> pytest tests/test_stage2_regression.py` (tự bỏ qua nếu không có).

## Hợp đồng dữ liệu engine tầng 2

item = {"id", "phash", "feat" (tầng 1, đã xoá giờ/đường dẫn), "emb" (384, L2), "tok" (256x64), "cell" (16x64),
        "stage1_manual": bool}
feat tầng 1: faces[{id(SFace b64 f16), box, center, area, px, det_score, sharpness, analyzed, eye_sharp,
  face_sharp, eyes_open, smile, yaw, pitch, look_away...}], poses[{points 13x[x,y,vis] (mũi, vai L/R, khuỷu L/R,
  cổ tay L/R, hông L/R, gối L/R, cổ chân L/R), more, box}], width, height, aspect, sharpness, subject_sharpness,
  brightness, clip_hi, clip_lo, exposure, exposure_abs, noise, tilt, phash, dhash, tiny, emb.
SFace vector: `items._unpack(face["id"], np.float16)` (đã L2-norm). Đầu dò thẩm mỹ: culler/data/aesthetic_dino.npy (w·emb).

#### pairs.py + structure.py 
`build_structure(items, subj{id: main_subjects}, pfeat{id: person_feats}, phase{id: h}, params,
                 must_link=[(a,b)], cannot_link=[(a,b)]) -> S` với
```
S = {"series":    {sid: {"subgroups": [gid], "persons": [pid], "confidence": float, "weak_links": [[g1, g2, p]],
                         "fragments": [[gid,...], ...]}},      # mảnh chuỗi cắt tại weak_links (§7.2)
     "subgroups": {gid: {"series": sid, "members": [id]}},     # gid dạng "s17.g2"
     "persons":   {pid: [id]},
     "item": {id: {"series": sid, "subgroup": gid, "persons": [pid]}},
     "pairs": {"a|b": [p_sub, p_seq]}   # chỉ cạnh đồ thị ứng viên, a < b, p sau ràng buộc cứng
     "cannot": ["a|b"],                 # cặp cấm nối
     "neighbors": {id: [[id2, p_sub, p_seq]]}}   # top-k láng giềng, sắp p_seq giảm dần rồi tie_key
```
Hàm tiện ích: `pair_p(S, a, b) -> (p_sub, p_seq)` (0,0 nếu ngoài đồ thị).

#### criteria.py, score.py, flags.py, explain.py 
`criteria(item, subj, pf, params) -> {"kind": "người|nhóm|thân|cảnh", <mã §5.3>: float|None}` (tuyệt đối).
`evaluate(items, subj, pfeat, S, phase, params) -> E` với
```
E = {id: {"kind", "q" (album, sau hiệu chỉnh pha, sau phạt lỗi), "q01", "q_sub" (ngữ cảnh subgroup),
          "parts": {mã: đóng góp có dấu, ngữ cảnh album}, "parts_sub": {...}, "crit": {...},
          "rank_in_subgroup": int, "r_sub": float in [-1, 0], "drop": float|None,
          "faults": [str tiếng Việt], "reject": str|None, "tier": None|"R1"|"R2"|"R3", "close": bool}}
```
`explain(E, winner, other, context="subgroup"|"album") -> str` tiếng Việt.

#### select.py, filter.py, topn.py 
`rank_album(cands, S, E, params, pins=(), bans=(), scope=None, budget=None, units=...) -> {"order": [id], "gain": {id: float}, "why": {id: (đơn vị, giá trị)}}`
`select_level(S, E, params, level, drop_rejects=False, overrides=None) -> {"keep": [id], "decisions": {...}, "queue": [[a, b, p]], "per_series": {...}}`
`rank_topn(S, E, params, pins, bans, options) -> {"order": [id], "reasons": {id: str}, "represented_by": {id: id}}`
Đầu ra khớp `session["stage2"]` §3.1.

S["item"][id] có thêm "phash", "orient" ("ngang"/"dọc"), "stage1_manual", "phase". Mọi cặp trong cùng nhóm nhỏ có cạnh trong S["pairs"].
