# Photo Culler — Kế hoạch triển khai Tầng 2 (đi kèm `docs/STAGE2_SPEC.md`)

> Đọc `docs/STAGE2_SPEC.md` trước. Kế hoạch này đủ để một session mới với một đội agent làm tiếp mà không cần ngữ cảnh khác.
> Quy ước: "§x" là mục trong SPEC. "D1" là album phát triển (sự kiện chạy, ảnh điện thoại, 379 ảnh → 252 ảnh sau tầng 1 ở chế độ Tự động).
> Không sửa tầng 1. Không commit/push nếu người dùng chưa yêu cầu.

---

## 0. Tiền đề và điều kiện bắt đầu

| Việc | Cách làm | Ghi chú |
|---|---|---|
| Môi trường | venv của repo, `pip install -r requirements.txt`, tải model như README | CPU |
| Dữ liệu D1 | Người dùng cung cấp link thư mục ảnh. Tải về **thư mục tạm ngoài repo** (ví dụ `$HOME/s2data/D1/`), không bao giờ đặt trong repo | R4 |
| Chạy tầng 1 trên D1 | `python -m culler run $HOME/s2data/D1 --mode auto` → tạo `.culler/` (features, geo, session). Kiểm: còn ~252–254 ảnh | Đầu vào thật của tầng 2 |
| Nhãn nháp D1 | Nếu người dùng đồng ý, file `data/labels_stage2_d1_draft.json` (chỉ tên file + chuỗi/nhóm nhỏ/ảnh tốt nhất, **không** mô tả ảnh). Chỉ dùng phát triển | Không bao giờ làm tập khoá |
| `.gitignore` | Thêm mẫu chặn ảnh và thư mục dữ liệu (`*.jpg`, `*.jpeg`, `*.png`, `*.heic` ngoài `tests/fixtures` sinh tổng hợp; `s2data/`; `.culler/`) | Phòng lỡ tay đưa ảnh vào repo |

Các nguyên mẫu đã chạy ở session thiết kế (chấm điểm, gom P-C, chọn P-D) **không** có ở session mới. Mọi công thức và tham số cần thiết đã nằm trong SPEC; triển khai lại từ SPEC, rồi đối chiếu số liệu §13 (chỉ để biết đã tái hiện đúng hướng, không để tinh chỉnh).

---

## 1. Đội agent và vai trò

| Vai trò | Model gợi ý | Sở hữu | Không được làm |
|---|---|---|---|
| **Trưởng nhóm / kiến trúc** | Opus | Hợp đồng dữ liệu (§3.1), `stage2_defaults.json`, tích hợp, quyết định khi bất đồng, nhật ký quyết định | Viết code lớn một mình; ôm toàn bộ ngữ cảnh |
| **Kỹ sư cấu trúc** | Opus | `subjects.py` (cùng kỹ sư ma trận), `person.py`, `pairs.py`, `structure.py`, `phase.py` | Đụng công thức ma trận |
| **Kỹ sư ma trận** | Opus | `criteria.py`, `score.py`, `flags.py`, `explain.py`, `main_subjects` | Đụng gom cụm |
| **Kỹ sư bộ chọn** | Opus/Sonnet | `select.py` (`rank_album`), `filter.py`, `topn.py` | Định nghĩa lại q hoặc cấu trúc |
| **Kỹ sư ứng dụng** | Sonnet | `pipeline.refine/topn`, `server.py` API, `series.html`, khối "Lọc thêm", CLI, export | Sửa logic engine |
| **Kỹ sư đánh giá & dữ liệu** | Sonnet | `tools/eval_stage2.py`, trang gắn nhãn `label.html`, sổ đăng ký album khoá, báo cáo | Xem kết quả album khoá trước mốc |
| **Kiểm thử** | Haiku/Sonnet | test bất biến, test đơn vị, fixture tổng hợp, test hồi quy hành vi | — |
| **Người phản biện** | Opus (agent riêng, ngữ cảnh sạch) | review mỗi mốc theo checklist §7; đặc biệt R1 (rò giờ/tên/thứ tự) và R4 (riêng tư) | Sửa code trực tiếp |

**Quy tắc làm việc nhóm**
- Mỗi agent chỉ đọc các mục SPEC liên quan + hợp đồng §3.1 + file mình sở hữu. Kết quả trao đổi qua file (code, `notes/stage2/*.md` ngoài repo hoặc trong thư mục tạm), không qua đoạn chat dài.
- Mỗi vòng: trưởng nhóm giao việc có đầu vào/đầu ra rõ → các kỹ sư làm song song → kiểm thử chạy test → phản biện review → trưởng nhóm tích hợp và ghi quyết định.
- Bất đồng kỹ thuật: mỗi bên ghi 5–10 dòng (đề xuất, bằng chứng, rủi ro) → trưởng nhóm quyết theo SPEC §14; nếu chạm ràng buộc cứng hoặc câu hỏi §15 → hỏi người dùng.
- Không agent nào tinh chỉnh tham số trên ca A/B/C hay cặp mâu thuẫn (đó là test hồi quy).

---

## 2. Bản đồ file

### 2.1 Tạo mới
```
culler/engine/stage2/__init__.py
culler/engine/stage2/ids.py          content_id(), strip_forbidden(feat) (xoá timestamp/path), rankdata/phash tie-break helpers
culler/engine/stage2/subjects.py     main_subjects(feat) -> {"people", "edge_people"}            (§5.1)
culler/engine/stage2/criteria.py     criteria(feat, subj) -> dict (tuyệt đối, None khi thiếu)      (§5.3)
culler/engine/stage2/person.py       person_feats(image_path, feat, subj) -> {vec, color, body_sharp}  (§4.2)
culler/engine/stage2/phase.py        phase_labels(feats) -> {id: phase}                             (§4.6)
culler/engine/stage2/pairs.py        candidate_graph(), pair_matrix() -> p_sub, p_seq (thưa) + cannot_link   (§4.3)
culler/engine/stage2/structure.py    build_structure(...) -> Structure{series, subgroups, person_ids, weak_links, pairs}  (§4.4–4.5)
culler/engine/stage2/score.py        score(members, context, weights, phase, structure) -> {q, q01, parts, kind}  (§5.4–5.6)
culler/engine/stage2/flags.py        flags(structure, scores) -> {id: fault[], reject, tier R1/R2/R3}  (§5.7)
culler/engine/stage2/explain.py      explain(winner, other, context) -> str tiếng Việt              (§5.8)
culler/engine/stage2/select.py       rank_album(units, q, sim, params, pins, bans, scope=None, budget=None)  (§7.2–7.3)
culler/engine/stage2/filter.py       select_level(structure, scores, flags, level, ...) -> keep, decisions, queue  (§6)
culler/engine/stage2/topn.py         rank(structure, scores, flags, params, pins, bans) -> order, reasons  (§7)
culler/engine/stage2/learn2.py       pairs_from_choice(category, ...), train_stage2()  (§11; dùng bảng SQLite của learn.py)
culler/data/stage2_defaults.json     (§10)
culler/app/templates/series.html
culler/app/templates/label.html      trang gắn nhãn L1–L4 (§12.2)
tools/eval_stage2.py                 chỉ số §12.3 + baseline + bootstrap theo album
tools/stage2_lockbox.py              sổ đăng ký album khoá (hash thư mục), đếm số lần chạy khoá
tests/test_stage2_invariance.py
tests/test_stage2_engine.py
tests/test_stage2_regression.py      chạy khi biến môi trường S2_D1_DIR trỏ tới D1, ngược lại skip
docs/STAGE2_SPEC.md, docs/STAGE2_PLAN.md (đã có)
```
### 2.2 Sửa (chỉ thêm, không đổi hành vi tầng 1)
| File | Thay đổi |
|---|---|
| `culler/app/pipeline.py` | `refine(folder, settings, level, log, progress)`, `topn(folder, n, options)`; đọc session, `effective_choice`, nạp feats từ cache, ghi `session["stage2"]` bằng `update_session` + `SESSION_LOCK`; `stage1_fingerprint`; chạy `person_feats` bằng `_run_pool` |
| `culler/app/server.py` | API §9.2; trang `series.html`, `label.html` |
| `culler/app/templates/home.html` | khối "Lọc thêm" §9.1 |
| `culler/app/export.py` | `export(..., stage="1"|"filter"|"topn")`, thư mục mặc định riêng, cảnh báo khi trùng thư mục tầng 1, cột `report.csv` §9.4 |
| `culler/app/cli.py` | lệnh `refine`, `topn`, `export --stage` §9.3 |
| `culler/engine/learn.py` | nhận category `s2_*` (bảng/trọng số riêng, không chạm `people`/`scene`) |
| `docs/ARCHITECTURE.md`, `README.md` | mô tả module tầng 2, lệnh mới, giấy phép |
| `.gitignore` | §0 |

---

## 3. Lộ trình và mốc

Mỗi mốc có **điều kiện ra** đo được. Không chuyển mốc khi điều kiện chưa đạt (hoặc trưởng nhóm ghi rõ lý do ngoại lệ).

### M0 — Chuẩn bị (0,5 ngày)
- Tải D1, chạy tầng 1, ghi số ảnh đầu ra.
- Nạp nhãn nháp D1 (nếu được đồng ý).
- Chốt `stage2_defaults.json` theo §10.
- Hỏi người dùng các câu §15 còn mở; ghi câu trả lời vào nhật ký quyết định.
- **Ra:** tầng 1 chạy xong trên D1; danh sách album phát triển/kiểm định/khoá dự kiến (có thể chưa đủ).

### M1 — Lõi chung + test bất biến (1–2 ngày)
- `ids.py`, `subjects.py`, `criteria.py`, `phase.py`.
- Test: `strip_forbidden` xoá `timestamp`/`path`; `content_id` ổn định; `main_subjects` trên fixture tổng hợp (người lạ sát mép to hơn bị đưa vào `edge_people`).
- Test bất biến khung (`test_stage2_invariance.py`): hàm nhận feats, hoán vị ngẫu nhiên × 5, đổi tên ngẫu nhiên, xoá timestamp → đầu ra giống hệt. Áp cho mọi hàm công khai khi chúng xuất hiện.
- **Ra:** test xanh; trên D1 `main_subjects(20261220_064409.jpg)` trả đúng 2 người chính, người sát mép ở `edge_people`.

### M2 — Cấu trúc (2–3 ngày)
- `person.py` (crop đệm vuông, exif_transpose, màu áo, nét thân; cache `.culler/stage2/person.npz`).
- `pairs.py` (đồ thị ứng viên, luật đặt tay §4.3, ràng buộc cứng, tin màu theo album).
- `structure.py` (gom lồng nhau, `person_ids`, `weak_links`, `pairs` top-k).
- Chạy E1, E2 (§4).
- **Ra:** trên D1 với nhãn nháp: mức "1 ảnh/nhóm nhỏ máy" mất 0 chuỗi nhãn; số nhóm nhỏ ~200–220, số chuỗi ~110–130 (cùng bậc với §13; lệch lớn → điều tra trước khi đi tiếp). Bất biến 100%.

### M3 — Ma trận (2–3 ngày, song song M2 sau khi M1 xong)
- `score.py` (2 ngữ cảnh, cổng, nhánh 4 loại, hiệu chỉnh pha, q01), `flags.py`, `explain.py`.
- Chạy E3, E4, E5.
- **Ra:** 8/8 cặp mâu thuẫn rõ đúng (§SPEC A14); C: 060109 là `fault`; các ảnh `reject` của D1 nằm trong 10 hạng cuối; câu giải thích tiếng Việt sinh được cho mọi cặp thắng/thua.

### M4 — Bộ chọn (2 ngày)
- `select.rank_album` (lazy greedy, luật thứ tự trong nhóm nhỏ, cổng R1/R2/R3, phá hoà phash).
- `filter.select_level` (ngân sách, sàn mức 2, ngưỡng tự bỏ, hàng đợi).
- `topn.rank` (G đầy đủ, φ_p, mảnh chuỗi, imp, ψ_h).
- Chạy E6–E9.
- **Ra:** lồng nhau Top-N 100% ở mọi cặp N; nhất quán ≥ 90%/80% (§7.7); hồi quy A14 đạt; bất biến 100%; đổi mức/đổi N < 1 s.

### M5 — Ứng dụng (2–3 ngày, bắt đầu khi hợp đồng §3.1 ổn định ở M2)
- `pipeline.refine/topn`, API, `home.html` khối "Lọc thêm", `series.html`, hàng đợi "Cần bạn xem", Ghim/Không lấy/Đổi, xuất, CLI, ghi `learn` category `s2_*`.
- Test app (`tests/test_app.py` mở rộng với `fake_engine`).
- **Ra:** chạy tay đủ luồng trên D1 qua web và CLI; xuất ra `<thư mục>_loc_manh`, `<thư mục>_top100` không chạm ảnh gốc, không xoá thư mục tầng 1; `stage1_fingerprint` đổi → báo "cũ".

### M6 — Công cụ đánh giá và gắn nhãn (2 ngày, song song M4–M5)
- `label.html` (L1 xáo, L2/L3 theo độ giống hoặc theo lựa chọn người dùng ở §15, L4 xáo + ô lý do, L5 tuỳ chọn), lưu `~/.photo-culler/eval/<hash album>.json` chỉ tên file.
- `tools/eval_stage2.py`: M1–M10, F1-a…g, M-q1…q3, baseline (Top-Q, MMR-CLS, ngẫu nhiên phân tầng, oracle), bootstrap theo album, bảng lỗi theo danh mục tình huống §8.
- `tools/stage2_lockbox.py`: đăng ký album khoá bằng hash; từ chối chạy chỉ số chi tiết trên album khoá trừ khi có cờ `--release` và ghi nhật ký (ngày, commit, người chạy, số lần).
- **Ra:** chạy được trên D1 với nhãn nháp; lockbox chặn đúng.

### M7 — Gắn nhãn của người dùng, chọn tham số, phát hành thử
- Người dùng gắn L1–L4 cho album phát triển/kiểm định và album khoá (khoá: gắn **trước** khi thấy bất kỳ đầu ra tầng 2 nào).
- Chọn tham số (λ, w_u, θ, CLOSE_MARGIN, L2 floor, q01 biến thể) trên tập kiểm định bằng lưới nhỏ; ghi mọi lần chạy.
- Phản biện review toàn bộ; chạy tập khoá **một lần** với `--release`.
- **Ra:** bảng §12.4 A1–A14; tính năng/mức nào không đạt thì tắt hoặc gắn nhãn "thử nghiệm"; báo cáo cho người dùng (không có ảnh, không mô tả ảnh).

### Giai đoạn 2 (sau MVP, mỗi mục là A/B trên tập kiểm định; chỉ giữ nếu thắng và không phá A1–A12)
re-ID OSNet thay DINO-crop; "đỉnh động tác" từ Pose (tiêu chí `action` + tách nhóm nhỏ khởi động); Hand Landmarker (che mặt, chữ V ngang ngực); HSEmotion (valence); IQA/thẩm mỹ (TOPIQ, CLIP+LAION, huấn luyện lại đầu dò `aes`); bộ nhận "chủ thể không phải mặt"; học chủ động cặp gần hoà; tầng 2 đổi đại diện bằng ảnh tầng 1 đã loại.

---

## 4. Thí nghiệm bắt buộc

Mỗi thí nghiệm: script trong `tools/` hoặc thư mục tạm, kết quả ghi bảng; chạy trên album phát triển; số trên kiểm định chỉ xem tổng.

| Mã | Câu hỏi | Cách đo | Quyết định |
|---|---|---|---|
| E1 | Tái hiện đường cong gom §13 với code thật | giữ/mất theo mức trên D1 (nhãn nháp) | lệch lớn → điều tra trước M3 |
| E2 | `person_ids` có cứu ca B và nhóm đồng phục? | B có ảnh ở Top-N@100; số cặp "2 người chính khác trong một nhóm nhỏ" | bắt buộc đạt B |
| E3 | Phân bố q theo `kind` có lệch nhánh? | hộp phân bố q01 theo kind trên ≥ 3 album | đặt `W.kind_*` |
| E4 | Hiệu chỉnh pha: trung vị trong pha so với 12 láng giềng CLS | M-q1 trên kiểm định | chọn một (Q13) |
| E5 | `group_ok` đếm mặt ≥ 40 px có `conf` | top-1 trong nhóm nhỏ ảnh đông | giữ nếu không kém |
| E6 | λ_fl có ích không? | M1, M9 proxy với λ_fl ∈ {0; 0,1; 0,3} | bỏ FL nếu không lợi |
| E7 | q01 tuyến tính bền vs trộn hạng | M-q1, M1, M2 | Q4 |
| E8 | Sàn chất lượng mức 2 | F1-c, F1-e, F1-g có/không sàn | giữ nếu F1-g không tăng |
| E9 | Mức 3 bằng budget = 1 vs Top-N với N = số chuỗi | F1-g, M4 ở cùng số ảnh | Q9 (kèm ý người dùng) |
| E10 | Nối ảnh đông cùng pha thành chuỗi (`t_cell ≥ 0,75`) | số ảnh giữ ở khởi động tập thể; F1-g | bật nếu F1-g không tăng |
| E11 | Ngưỡng `AUTODROP_P` và kích thước hàng đợi | số cặp hỏi, tỉ lệ cặp thật sự mơ hồ | hiệu chỉnh isotonic khi có nhãn |
| E12 | Hiệu năng album lớn | thời gian và RAM với 2.000 ảnh tổng hợp/thật (đồ thị ứng viên K = 40) | A13 |

---

## 5. Dữ liệu và giao thức gắn nhãn

1. **Nguồn album:** người dùng cung cấp (link thư mục). Mỗi album tải vào thư mục tạm riêng ngoài repo. Không gửi ảnh hay mô tả ảnh ra dịch vụ ngoài; không tìm web bằng nội dung ảnh.
2. **Sổ album** (ngoài repo, `~/.photo-culler/eval/registry.json`): mã album (D1, D2…, K1, K2…), thể loại chung, vai trò (phát triển/kiểm định/khoá), hash thư mục, ngày gắn nhãn, người gắn. Không có tên khách hay tên album thật.
3. **Thứ tự làm:** chọn vai trò album **trước** khi chạy tầng 2 trên album đó. Album khoá: gắn nhãn đầy đủ L1–L4 trước, rồi mới được chạy tầng 2 (chỉ qua lockbox).
4. **Gắn nhãn:** theo §12.2. L1 và L4 xáo ngẫu nhiên; L2/L3 theo quyết định của người dùng (§15 câu 3; mặc định theo độ giống).
5. **Nhãn agent:** chỉ cho album phát triển, chỉ khi người dùng cho phép agent xem ảnh; ghi rõ nguồn nhãn trong file.
6. **Định dạng nhãn** (chỉ tên file):
```json
{"album": "D2", "role": "dev", "labeler": "user",
 "stars": {"<file>": 3},
 "series": [{"id": "S1", "importance": 2, "subgroups": [{"files": ["<file>"], "best": "<file>", "best_reasons": ["mắt"]}]}],
 "persons": {"<file>": ["A", "B"]}}
```
7. **Đồng thuận:** một album chấm L1 lại sau ≥ 1 tuần → κ có trọng số.

## 6. Đánh giá theo album và phần kiểm tra khoá

- `tools/eval_stage2.py --split dev|val` in chỉ số + baseline + KTC bootstrap theo album; `--split val` chỉ in tổng.
- `tools/stage2_lockbox.py --release` là cách **duy nhất** chạy trên album khoá; ghi nhật ký (commit, ngày, số lần) vào `~/.photo-culler/eval/lockbox_log.json`; lần chạy thứ 2 trên cùng album + cùng phiên bản bị từ chối.
- Album khoá bị "mở" (xem chi tiết để sửa) → chuyển sang phát triển, đăng ký album khoá thay thế.
- Album khoá không bao giờ ghi vào `learn.py` (kiểm bằng hash thư mục trong pipeline).
- Báo cáo cho người dùng: bảng A1–A14, baseline, KTC, danh sách lỗi theo danh mục tình huống (chỉ tên file và mã danh mục).

## 7. Danh sách test

| Nhóm | Test | Khi chạy |
|---|---|---|
| Bất biến (bắt buộc) | hoán vị × 5, đổi tên ngẫu nhiên, xoá timestamp, đổi mtime → `series`, `subgroup`, `items`, `filter.keep` (mọi mức), `topn.order` y hệt | mọi commit |
| Rò rỉ | quét mã engine tầng 2: không đọc `timestamp`, `path`, `mtime`; không `sorted()` theo tên; phân vị dùng `rankdata` | mọi commit (test tĩnh đơn giản bằng grep/AST) |
| Đơn vị | `main_subjects`, `criteria` (None khi thiếu), cổng size×face_ok, `flags` 3 cấp và ngoại lệ ảnh duy nhất, φ/ψ lõm, lồng nhau Top-N, luật thứ tự trong nhóm nhỏ, ghim > N báo lỗi | mọi commit |
| Hợp đồng | `session["stage2"]` khớp schema §3.1; `stage1_fingerprint` đổi → "cũ" | mọi commit |
| Ứng dụng | API, xuất không chạm gốc, thư mục riêng, cảnh báo trùng thư mục tầng 1, CLI | mọi commit |
| Hồi quy hành vi | A14 trên D1 (skip nếu không có `S2_D1_DIR`) | mỗi mốc |
| Nhất quán | §7.7 trên D1 | mỗi mốc |
| Riêng tư | không file ảnh trong `git status`; nhãn trong repo chỉ có tên file; không mô tả ảnh trong tài liệu/commit | trước mỗi commit |

## 8. Rủi ro và giảm thiểu

| Rủi ro | Giảm thiểu |
|---|---|
| Gộp nhầm người khác nhau (đồng phục, góc máy đứng yên) → mất người | cấm nối, tin màu theo album, `person_ids` bắt buộc, phủ người ở Top-N, mặc định tách khi phân vân, F1-g là chỉ số an toàn chính |
| Chủ thể rất nhỏ (mặt < 0,1%) | tách, chỉ nối khi cảnh gần trùng khít + cùng màu; báo riêng người xa |
| Trọng số ma trận chỉnh trên một album điện thoại | kiểm trên album cưới/sân khấu; `W.kind_*` học được; học từ người dùng có sàn |
| `face_sharp` thu 256 px không thấy mờ nhẹ ở mặt rất to | chấp nhận (mờ nhẹ không chặn); giai đoạn 2 thang nét ở độ phân giải gốc |
| Rò giờ/tên/thứ tự qua phá hoà hoặc sắp ổn định | `ids.py` tập trung; test bất biến + test tĩnh |
| Quá ít album nhãn | MVP 6 + 4; báo KTC; không tuyên bố hơn dữ liệu |
| Nhãn L2 bị dẫn dắt bởi thứ tự | B-cubed theo cặp; mặc định hiện theo độ giống |
| Người dùng kỳ vọng sai ở mức 3 | cảnh báo cam, "giảm thêm tối đa X ảnh", hiện chuỗi nhiều cảnh |
| Export xoá bản chép tầng 1 | thư mục riêng mặc định, hỏi lại khi trùng |
| Tầng 1 đổi sau khi chạy tầng 2 | `stage1_fingerprint`, ghi đè theo id nội dung |
| Agent ôm quá nhiều ngữ cảnh | chia vai trò §1, giao tiếp qua file, mỗi agent chỉ đọc mục SPEC liên quan |
| Rò dữ liệu khách ra repo công khai | `.gitignore`, test riêng tư, phản biện kiểm trước commit |

## 9. Định nghĩa hoàn thành (MVP)

1. M0–M6 đạt điều kiện ra; test §7 xanh.
2. Trên D1: hồi quy A14 đạt, nhất quán §7.7 đạt, hiệu năng A13 đạt.
3. Công cụ gắn nhãn và lockbox sẵn sàng; hướng dẫn gắn nhãn tiếng Việt cho người dùng (≤ 1 trang).
4. Tài liệu cập nhật: `README.md` (lệnh mới, giao diện), `docs/ARCHITECTURE.md` (module tầng 2), giấy phép.
5. Báo cáo cho người dùng: đã làm gì, số liệu trên D1 (ghi rõ là album phát triển, nhãn nháp), việc còn chờ (nhãn của người dùng, tập khoá, M7), các câu hỏi §15 còn mở.
6. Phát hành chính thức (M7) chỉ khi A1–A12 đạt trên tập khoá.
