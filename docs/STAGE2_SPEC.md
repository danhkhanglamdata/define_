# Photo Culler — Đặc tả Tầng 2: "Lọc mạnh hơn" và "Chọn N ảnh đẹp" (v0.9, BẢN THIẾT KẾ, CHƯA CODE)

> Tài liệu này tổng hợp kết quả của một đội chuyên gia (thị giác máy tính, khoa học dữ liệu, nhiếp ảnh sự kiện, UX) sau một vòng khảo sát, một vòng thiết kế riêng và một vòng thảo luận chéo. Kiến trúc sư trưởng đã chốt các điểm bất đồng (mục 14).
> Mọi con số ở đây đo trên **một album phát triển** (gọi là **D1**: sự kiện chạy, ảnh điện thoại, 379 ảnh → 252 ảnh sau tầng 1), bằng **nhãn nháp do agent gắn**. Chúng dùng để so phương án, **không** phải độ chính xác đã kiểm chứng.
> Kế hoạch triển khai: `docs/STAGE2_PLAN.md`.

---

## 1. Mục tiêu và phạm vi

### 1.1 Mục tiêu
Tầng 2 lấy **đầu ra của tầng 1** làm đầu vào và cung cấp hai tính năng. Tính năng 1 là xương sống của tính năng 2.

1. **Lọc mạnh hơn.** Sau tầng 1 vẫn còn nhiều ảnh không trùng nhưng thuộc cùng một **chuỗi hoạt động liên tục của cùng chủ thể** (chạy từ xa lại gần, một bài khởi động, cả nhóm chụm tay). Tính năng này gom tiếp thành **chuỗi → nhóm nhỏ → ảnh**, rồi giữ một số ảnh tốt nhất mỗi chuỗi (1 hoặc vài ảnh, tuỳ mức). Người dùng lọc tay tiếp sau đó.
2. **Chọn N ảnh đẹp.** Người dùng chọn N (ví dụ 100, 200, hoặc 30%). Máy trả về N ảnh **đẹp nhưng phủ đủ**: đủ chuỗi, đủ người chính, đủ các phần của buổi chụp, không dồn nhiều ảnh vào một cảnh hay một người.

"Đẹp" được chấm bằng **ma trận nhiều tiêu chí**, trong đó không tiêu chí nào thắng tuyệt đối. Ví dụ "chủ thể to và gần" là tiêu chí nặng nhất, nhưng ảnh to mà bị che mặt hoặc nhắm mắt vẫn có thể thua ảnh xa hơn một chút mà cười, mở mắt và vẫn rõ.

### 1.2 Trong phạm vi (MVP)
- Dựng cấu trúc chuỗi / nhóm nhỏ / người chính / pha chỉ từ nội dung ảnh.
- Ma trận tiêu chí có giải thích bằng tiếng Việt.
- Lọc mạnh 3 mức, hàng đợi "Cần bạn xem" cho ca mơ hồ.
- Chọn N có phủ, lồng nhau theo N, ghim / không lấy / đổi ảnh.
- Giao diện web tiếng Việt, CLI, xuất ra thư mục riêng, `report.csv`.
- Học từ thao tác người dùng (`~/.photo-culler`).
- Công cụ gắn nhãn và đánh giá theo album, có tập kiểm khoá.

### 1.3 Ngoài phạm vi MVP (giai đoạn 2, chỉ làm sau A/B trên tập kiểm định)
- Mô hình tái nhận dạng người (re-ID, ví dụ OSNet).
- Tín hiệu "đỉnh động tác" từ Pose, Hand Landmarker, HSEmotion, mô hình IQA/thẩm mỹ mới (TOPIQ, MUSIQ, LIQE, CLIP-IQA, LAION).
- Cho tầng 2 đổi ảnh đại diện bằng các ảnh tầng 1 đã loại (`g["members"]`).
- Sửa tầng 1 (không được sửa; xem 1.4).

### 1.4 Ràng buộc cứng (người dùng đã chốt, không thương lượng)
| # | Ràng buộc | Hệ quả kỹ thuật bắt buộc |
|---|---|---|
| R1 | **Không dựa vào giờ chụp, tên file hay thứ tự file** để gom nhóm hoặc quyết định | Xoá `timestamp` và `path` khỏi dict trước khi vào engine; id = hash nội dung; sắp theo id; phá hoà bằng `phash`; mọi phân vị dùng hạng trung bình (`rankdata`); test bất biến chạy ở mọi commit |
| R2 | Ảnh gốc không bao giờ bị sửa, xoá, di chuyển | Chỉ chép ra thư mục đầu ra **riêng** của tầng 2 |
| R3 | Chạy trên CPU | Tầng 2 dùng lại đặc trưng tầng 1; đặc trưng mới cache riêng; không tăng `FEATURE_VERSION` |
| R4 | Ảnh khách là riêng tư; repo công khai | Không gửi ảnh, mô tả ảnh, tên khách ra ngoài (kể cả tìm web). Không đưa ảnh, tên khách, tên album vào repo. Nhãn trong repo chỉ có tên file |
| R5 | Giao diện và tài liệu người dùng bằng tiếng Việt | Mọi lý do, cảnh báo, nhãn nút bằng tiếng Việt |
| R6 | Ghi rõ giấy phép thư viện/mô hình | Mục 16 |
| R7 | Đánh giá khách quan | Chia theo album; tập khoá không ai xem trong lúc phát triển; nhãn độc lập với máy; đo đúng thứ người dùng quan tâm (mục 12) |
| R8 | Tầng 1 đã ổn, không sửa | Tầng 2 chỉ đọc `session.json`, `features.json`, `geo/` |

---

## 2. Thuật ngữ (dùng thống nhất trong code, giao diện, tài liệu)

| Hiện cho người dùng | Tên trong code | Định nghĩa vận hành |
|---|---|---|
| **chuỗi** | `series` | Các ảnh của **cùng (các) người chính** trong một hoạt động liên tục. Hậu cảnh, khoảng cách, động tác có thể đổi. Ví dụ: một người chạy từ xa lại gần, hậu cảnh đổi từ toà nhà sang hàng cây |
| **nhóm nhỏ** | `subgroup` | Bên trong một chuỗi: cùng người chính, cùng chỗ/hậu cảnh, cùng khoảng cách, cùng hướng ảnh (ngang/dọc), cùng động tác. "Chỉ cần 1 ảnh". Đây là từ chính người dùng dùng |
| **người chính** | `person_id` | Cụm danh tính mềm (không tên) của chủ thể được chụp chủ ý. Người qua đường, người sát mép không phải người chính |
| **pha** | `phase` | Phần lớn của buổi chụp, gom thô theo nội dung (cảnh, độ sáng, màu), ví dụ "đêm tập trung", "khởi động", "chạy phố". Không dùng giờ |
| **điểm đẹp** | `q` (thô), `q01` (album, 0..1) | Điểm của **một ảnh**, từ ma trận tiêu chí. Không chứa phủ/đa dạng |
| **phủ** | `coverage` | Bộ ảnh chọn có ít nhất 1 ảnh cho mỗi đơn vị (chuỗi, nhóm nhỏ, người chính, pha, hướng ảnh), lợi ích giảm dần cho ảnh thứ 2, 3… của cùng đơn vị |
| **lỗi chặn** ("kém hơn ảnh cùng nhóm") | `fault` | Ảnh vẫn hợp lệ nhưng **thua mọi ảnh không lỗi trong cùng nhóm nhỏ**: mờ hơn hẳn, mờ tuyệt đối, phơi sáng hỏng, người lạ chen tiền cảnh |
| **ứng viên loại** ("ảnh lỗi") | `reject` | Ảnh không có chủ thể hữu ích: chụp nhầm mặt đường, đường trống lặp, mờ nặng không mặt không thân |
| **mức lọc** | `level` 1/2/3 | Gọn / Mạnh / Rất mạnh |
| **ghim**, **không lấy** | `pin`, `ban` | Thao tác người dùng ở tầng 2 (ràng buộc cứng cho Top-N) |
| **chọn tay tầng 1** | `stage1_manual` | Ảnh người dùng đã chọn tay ở tầng 1. Khác với ghim |
| **ảnh thay thế** | `replaced_by` | Ảnh được giữ đại diện cho ảnh bị bỏ |

Không dùng chữ "khoảnh khắc" trong code và giao diện (trong các bản nháp nó từng mang hai nghĩa khác nhau).

---

## 3. Luồng dữ liệu tổng thể

```
0. Đầu vào: với mỗi nhóm tầng 1, lấy export.effective_choice(g)  (tôn trọng lựa chọn tay)
   → nạp feats từ cache tầng 1 → XOÁ timestamp, path → id = sha1(nội dung) → sắp theo id
1. main_subjects(feat)                      ma trận §5.1 (một hàm duy nhất, mọi phần dùng chung)
2. criteria(feat, subj)                      ma trận §5.3 (tuyệt đối, cache)
3. person_feats(ảnh, subj)                   §4.2 (đọc lại ảnh, cache .culler/stage2/person.npz)
4. phase(feats)                              §4.6
5. pairs: p_sub, p_seq trên đồ thị ứng viên + cấm nối     §4.3
6. structure: series, subgroups, person_ids, weak_links   §4.4–4.5
7. score(context="subgroup") và score(context="album")    §5.5 → q, q01, parts, faults
8. flags(): fault / reject (một hàm)                       §5.7
9a. filter.select(level)    < 1 s, đổi mức tức thì        §6
9b. topn.rank_album(...)    < 1 s, đổi N chỉ cắt thứ tự   §7
```
Bước 1–8 tính một lần (có cache). Bước 9a/9b là hai "khung nhìn" rẻ trên cùng cấu trúc. Phụ thuộc hai chiều phải giữ: ma trận cần nhóm nhỏ (để tính "mờ hơn hẳn trong nhóm"), cấu trúc cần `main_subjects` của ma trận. Không ai viết bản "mặt chính" thứ hai.

### 3.1 Hợp đồng `session["stage2"]`
```json
{
 "version": 1, "stage1_fingerprint": "<hash các group.key + lựa chọn tầng 1>", "feature_version": "s2-1",
 "params": {"...": "bản sao stage2_defaults.json đã dùng, để tái lập"},
 "items": {"<id>": {"file": "<chỉ dùng khi xuất/hiển thị>",
     "series": "s17", "subgroup": "s17.g2", "persons": ["p5"], "phase": "h3", "kind": "người|nhóm|thân|cảnh",
     "q": 1.42, "q01": 0.81, "parts": {"size": 0.9, "face": 0.3},
     "rank_in_subgroup": 0, "faults": ["mờ hơn hẳn ảnh cùng nhóm"], "reject": null, "close": false,
     "stage1_manual": false}},
 "series": {"s17": {"subgroups": ["s17.g1", "s17.g2"], "persons": ["p5"], "confidence": 0.83,
                    "weak_links": [["s17.g1", "s17.g2", 0.34]]}},
 "pairs": {"<id>": [["<id2>", 0.91, 0.95]]},
 "filter": {"level": 2, "drop_rejects": false, "keep": ["<id>"],
            "decisions": {"<id>": {"keep": false, "replaced_by": "<id>", "p_same": 0.91, "reason": "…"}},
            "queue": [["<id>", "<id2>", 0.52]]},
 "topn": {"order": ["<id>"], "reasons": {"<id>": "…"}, "represented_by": {"<id>": "<id>"}, "n": 100},
 "overrides": {"pin": [], "ban": [], "keep": [], "drop": [], "pair_answers": [["<id>", "<id2>", "same|diff"]]}
}
```
- Mọi id là hash nội dung. Tên file chỉ có ở trường `file` để hiển thị và xuất.
- Tầng 1 đổi (`stage1_fingerprint` khác) → cả khối đánh dấu "cũ", giao diện báo; ghi đè tay giữ lại theo id nội dung.

---

## 4. Dựng cấu trúc (lõi của tính năng 1)

### 4.1 Phát hiện quan trọng dẫn tới thiết kế
- Đặc trưng toàn ảnh của tầng 1 (DINO CLS, patch token) **gom theo địa điểm, không theo người**: ở sự kiện chạy nhiều người chạy qua cùng một phông; bộ tiền xử lý DINO (`shortest_edge 256` → `center_crop 224`) chỉ nhìn ô vuông giữa, với ảnh dọc 9:19,5 bỏ mất đầu người gần máy.
- Gom chỉ theo cảnh (CLS + t_cell) ở mức "1 ảnh/chuỗi" làm **mất hẳn 51/99 chuỗi nhãn** trên D1, phần lớn là mất người.
- Tách nhóm nhỏ thì dễ (AUC 0,97–0,98 với CLS/t_cell). Nối nhóm nhỏ thành chuỗi ở chỗ nhiều người chạy qua thì khó (t_cell AUC 0,54; màu áo 0,74; SFace 0,73).
→ Cần **đặc trưng ngoại hình người** mới, và mặc định **phân vân thì tách, phân vân thì giữ**.

### 4.2 Đặc trưng ngoại hình người (`person_feats`)
1. Vùng người = người chính từ `main_subjects(feat)` (§5.1): ghép hộp Pose ↔ hộp mặt; kéo hộp Pose lên 15% chiều cao để có đầu; mặt không nằm trong hộp Pose nào thì mở rộng hộp mặt (ngang 1,2× bề rộng mỗi bên, dọc ~6× chiều cao xuống dưới). Tối đa 2 người chính. **Không** lấy "2 người to nhất" (ở `20261220_064409.jpg` người to nhất là người lạ sát mép).
2. Đọc ảnh, `ImageOps.exif_transpose`, thu về cạnh dài 1600 px, cắt từng vùng.
3. DINO CLS trên ảnh **đệm vuông** (không center-crop), L2-norm, 384 chiều → vector ngoại hình.
4. Màu áo: dải 20–55% chiều cao × 25–75% chiều ngang của hộp, histogram HSV 12×4×4, so bằng Bhattacharyya.
5. **Độ tin màu theo album:** nếu trung vị độ giống màu của các cặp ngẫu nhiên khác cảnh > 0,6 (đồng phục, áo cưới) thì tắt luật cấm nối theo màu và giảm trọng số màu.
6. Độ nét vùng thân (trên crop) cho loại ảnh `thân` (§5.2).
Chi phí đo: ~0,3 s/ảnh CPU (252 ảnh ~80 s), song song bằng `_run_pool`. Cache `.culler/stage2/person.npz`, khoá = khoá cache ảnh tầng 1 + `STAGE2_FEATURE_VERSION`.

### 4.3 Mô hình cặp và ràng buộc
**Đồ thị ứng viên:** hợp láng giềng K = 40 theo CLS, theo t_cell và theo vector người. Cặp ngoài đồ thị có p = 0.

**Vector cặp:** `[CLS, t_cell, t_best, cùng_hướng, có_người_cả_hai, người_DINO·có, màu·có·tin_màu, SFace·có_SFace(mặt ≥ 100 px), có_SFace]`.

**Hai đầu ra:** `p_sub(i,j)` (cùng nhóm nhỏ), `p_seq(i,j) = max(p_seq, p_sub)` (cùng chuỗi).

**Trọng số khởi đầu (luật đặt tay, trước khi có nhãn):**
```
person = max( 0,6·clip((DINO_người − 0,55)/0,30) + 0,4·clip((màu − 0,45)/0,40),  clip((SFace − 0,40)/0,30) )
scene  = (t_cell + CLS)/2
p_sub ≈ scene                 khi scene ≥ 0,78 và person ≥ 0,5   (ngược lại 0)
p_seq ≈ (scene + person)/2    khi scene ≥ 0,6  và person ≥ 0,6   (ngược lại 0)
```
Khi có nhãn từ ≥ 3 album: hồi quy logistic theo cặp, **không cân lớp** (cân lớp làm thổi phồng xác suất), **ràng buộc dấu** (giống hơn không làm giảm p), prior L2 kéo về luật đặt tay, hiệu chỉnh isotonic trên album kiểm định.

**Ràng buộc cứng sau mô hình (không học):**
| Luật | Điều kiện | Tác dụng |
|---|---|---|
| Cấm nối | (cả hai mặt chính ≥ 100 px và SFace < 0,25) hoặc (cả hai có người, tin màu bật, màu áo < 0,30) | `p_sub = p_seq = 0`. Trên D1: chặn đúng 13.616/31.164 cặp khác chuỗi, chặn nhầm 97/462 cặp cùng chuỗi (nhầm về phía an toàn: giữ thừa) |
| Ảnh đông người | ≥ 6 mặt ở một trong hai ảnh | chỉ nối nếu `t_cell ≥ 0,88` |
| Khác hướng ảnh | ngang ↔ dọc | `p_sub × 0,5` (khác nhóm nhỏ, có thể cùng chuỗi) |
| Không người ở cả hai | cảnh, đường trống, bàn tay | chỉ dùng cảnh, nối khi `t_cell ≥ 0,85` |
| Vật là chủ thể | huy chương, đồng hồ, giày… (nhánh `cảnh`) | gom theo cảnh chặt, không áp cấm nối "khác người" |

### 4.4 Gom cụm lồng nhau
1. **Chuỗi:** average linkage trên `1 − p_seq`, cắt ở `p ≥ θ_seq = 0,2`.
2. **Nhóm nhỏ:** trong từng chuỗi, average linkage trên `1 − p_sub`, cắt ở `p ≥ θ_sub = 0,4`.
3. Không dùng single linkage (gộp dây chuyền 4.741–7.065 cặp khác chuỗi so với 45–135 của average).
4. Không phép gộp nào xuyên qua cấm nối, ở mọi mức.
5. Tất định: sắp theo id nội dung; phá hoà bằng `phash`.
6. **`weak_links`:** cặp nhóm nhỏ trong chuỗi nối với `p_seq < 0,5` (ví dụ `20261220_063121.jpg` nối với `20261220_063054(0).jpg` ở 0,34). Dùng để cảnh báo trên giao diện và để Top-N chia phần thưởng chuỗi theo từng mảnh.
7. Ghi chú: chỉnh θ_seq không cứu được lỗi gộp nhầm người. Thử θ_seq 0,3 cứu được chuỗi B nhưng phủ tổng ở N = 100 giảm 69 → 65 (chuỗi kiểu A bị chẻ vụn). Cách sửa là `person_ids` (§4.5) và re-ID ở giai đoạn 2.

### 4.5 Người chính (`person_ids`) — BẮT BUỘC từ MVP
- Average linkage trên khoảng cách người (vector ngoại hình + SFace khi mặt ≥ 100 px), cùng luật cấm nối §4.3. Không chắc thì **tách**.
- Lý do bắt buộc: khi không có đơn vị người, chuỗi hai người chạy cùng nhau (ca B) bị gộp với hai người khác mặc đồng phục giống và **mất trắng ở N = 100**.

### 4.6 Pha (`phase`) — một module dùng chung
- Vector pha: [CLS trung bình, độ sáng **toàn ảnh**, màu toàn ảnh (Lab trung bình)].
- Gom thô k ≤ 8, chọn k theo silhouette. Bắt buộc bất biến thứ tự: khởi tạo tất định theo id nội dung (ví dụ k-means++ với seed cố định trên dữ liệu đã sắp theo id), hoặc gom phân cấp.
- Dùng cho: hiệu chỉnh độ sáng/nét của ma trận (§5.4), đơn vị phủ pha của Top-N (§7), câu giải thích ("tối hơn các ảnh cùng phần đêm").

---

## 5. Ma trận tiêu chí "ảnh đẹp"

### 5.1 Chủ thể (`main_subjects(feat)`) — hàm dùng chung
- Mặt chính: các mặt ≥ 40 px có tâm `0,1 < x < 0,9` và cỡ ≥ 50% mặt lớn nhất; trong đó giữ mặt ≥ 60% mặt giữa lớn nhất. Không có mặt nào gần giữa thì lấy theo cỡ.
- Ghép mặt ↔ hộp Pose theo chồng lấn → danh sách người chính. Người sát mép có hộp to hơn trả riêng ở `edge_people` (dùng cho tiêu chí người lạ).
- Bằng chứng: ở `20261220_064409.jpg`, mặt to nhất (142 px, x = 0,91) là người lạ; hai người chính 99 và 101 px.

### 5.2 Loại ảnh (nhánh chấm)
| `kind` | Điều kiện | Chấm |
|---|---|---|
| `người` | 1–2 mặt chính, face-centric (mặt chính gần giữa, không bị mép cắt) | công thức §5.5 đầy đủ |
| `nhóm` | ≥ 3 mặt chính ≥ 40 px | như `người`, thêm `group_ok`; mặt 40–60 px tính với `conf` thấp |
| `thân` | có người chính theo Pose nhưng không có mặt đọc được (chụp sau lưng, quay đi, mặt bị che) | `size` từ chiều cao thân; `sharp` trên vùng thân; có phạt `cut`; không tính `face`, `expr`; **không** cộng thêm `aes` |
| `cảnh` | không có người chính (cảnh, đường trống, vật, bàn tay chụm) | `size`, `face`, `expr` = 0; `aes` trọng số `W.aes + 0,8`; không phạt `cut`, `intruder`, `occluded` |
Mỗi nhánh có một hằng số dịch `W.kind_*` (khởi đầu 0) học được, để các nhánh cùng thang trong album. Báo cáo phân bố q theo `kind` trên ≥ 3 album trước khi chốt.

### 5.3 Bảng tiêu chí
Mọi giá trị về 0..1. `None` = không đo được → bỏ khỏi tổng, **không** tính là 0 hay 1 (20% mặt chính trên D1 có `analyzed = False`).

| Mã | Ý nghĩa | Cách đo (từ đặc trưng tầng 1, trừ ghi chú) |
|---|---|---|
| `size` | chủ thể to/gần | `scale = max(6·px_mặt_chính_lớn_nhất/cạnh_dài, chiều_cao_thân_Pose)`; `size = clip((ln scale − ln 0,08)/(ln 0,75 − ln 0,08))` (log, bão hoà); nhân `(1 − 0,5·cut)` |
| `cut` | chủ thể bị mép khung cắt | hộp mặt chính chạm mép trái/phải/trên/**dưới** (< 2%) → 1,0; thân ≥ 60% chiều cao người lớn nhất chạm mép trái/phải → 0,5 |
| `intruder` | người lạ chen | tuyệt đối: mặt to nhất sát mép (x < 0,12 hoặc > 0,88) trong khi có mặt gần giữa ≥ 50% cỡ nó. Tương đối (`people.intruders`): **chỉ khi nhóm nhỏ ≥ 3 ảnh** |
| `eyes`, `eyes_min` | mở mắt (trung bình theo độ tin; mặt chính kém nhất) | `clip((eyes_open − 0,2)/0,55)`, chỉ mặt `analyzed`, trọng số `conf(px) = clip((px − 40)/80)` |
| `look` | nhìn về máy | `1 − clip((|yaw| − 15°)/40°)` |
| `occluded` | mặt bị che/không đọc được | tỉ lệ mặt chính `analyzed = False`; cổ tay Pose (vis > 0,5) nằm trong hộp mặt → 0,7 |
| `face_ok` (cổng) | "mặt dùng được" | `(0,50·eyes_min + 0,20·eyes + 0,30·look)·(1 − 0,6·occluded)`; có mặt mà không đọc được → 0,45; không có mặt → None |
| `smile` | cười | `clip(smile/0,6)·conf(px)` (smile của mặt < 40 px là nhiễu) |
| `gesture` | vẫy, giơ tay, chữ V cao | cổ tay cao hơn vai ≥ 1% khung (Pose) |
| `group_ok` | cả nhóm ổn (≥ 3 mặt) | tỉ lệ mặt (≥ 40 px, trọng số `conf`) có `analyzed`, mắt ≥ 0,4, |yaw| < 40° |
| `people_cov` | ảnh có đủ người chính của nhóm nhỏ/chuỗi | số người chính của nhóm nhỏ có mặt trong ảnh ÷ số người chính của nhóm nhỏ. **Chỉ ngữ cảnh `subgroup`** |
| `sharp` | nét chủ thể | mặt chính ≥ 100 px và `analyzed`: `0,5·face_sharp + 0,5·eye_sharp`; ảnh `thân`: nét vùng thân; còn lại `sharpness` toàn ảnh. **Không dùng `subject_sharpness` để so mờ** (hay bắt hậu cảnh) |
| `sharp_abs` | nét so với album | phân vị (`rankdata`) của `subject_sharpness` trong album; trọng số nhỏ |
| `expo` | phơi sáng | nhóm nhỏ: `−2·|br − trung vị nhóm|`; album: `1,5·(exposure_abs − 1) − 2·max(0, |br − trung vị pha| − 0,08)`. Không dùng `exposure` (bão hoà) |
| `aes` | thẩm mỹ chung | phân vị album của `aesthetic_dino · CLS` (đầu dò có sẵn) |
| `junk` | ảnh lỗi/trống | (không người và `aes` < p15 album) hoặc (chụp nhầm: không mặt, không thân, kết cấu đồng nhất) hoặc (thân to bị cắt, không mặt đọc được, `aes` < 0,5) |
| ~~`noise`~~, ~~`tilt`~~ | không dùng | `noise` tương quan 0,76 với độ nét (phạt nhầm ảnh nét); `tilt` vô nghĩa với ảnh phố dọc |

Tương quan Spearman giữa tiêu chí trên D1: cao nhất size–face 0,51, sharp–aes 0,44, còn lại ≤ 0,32 (ít đếm trùng).

### 5.4 Hai ngữ cảnh chuẩn hoá
| Ngữ cảnh | Dùng cho | Quy tắc |
|---|---|---|
| `subgroup` | xếp hạng trong nhóm nhỏ | Nét: chênh so với ảnh nét nhất nhóm **trên cùng thang** (mặt so mặt, toàn ảnh so toàn ảnh), `drop = chênh / SH_SCALE` (mặt 0,8; toàn ảnh 1,3). Sáng: lệch trung vị nhóm. Người lạ tương đối khi nhóm ≥ 3. Có `people_cov` |
| `album` | `q01` cho Top-N **và** so các ảnh đại diện giữa các nhóm nhỏ của cùng chuỗi (lọc mạnh mức 2/3) | Chỉ thang tuyệt đối: `sharp_abs`, sáng so với **pha**; **không** so nét tương đối (mặt xa luôn kém nét hơn mặt gần: chấm cả chuỗi A theo nét tương đối chặn nhầm 2/5 ảnh) |

Hiệu chỉnh pha: `q_pha = q − 0,6·(trung vị q trong pha − trung vị q album)` nếu pha ≥ 8 ảnh, ngược lại dùng trung vị q của 12 láng giềng CLS. Không tăng hệ số 0,6 (sẽ đẩy ảnh đêm xấu lên); phủ phần đêm là việc của bộ chọn.

### 5.5 Kết hợp
```
fo   = face_ok (None → 0,45 nếu có mặt mà không đọc được)
conf = độ tin biểu cảm theo cỡ mặt chính lớn nhất
q = W.size · size · (0,35 + 0,65·fo) · (1 − 0,5·cut)       # CỔNG: to/gần chỉ đủ điểm khi mặt dùng được
  + W.face · (fo − 0,6) · max(conf, 0,3)
  + W.expr · smile · conf
  + W.gest · gesture
  + W.group · (group_ok − 0,7)                              # chỉ khi ≥ 3 mặt
  + W.pcov · (people_cov − 1)                               # chỉ ngữ cảnh subgroup
  + W.sharp · sharp_term       # subgroup: −0,6·min(drop, 2) + 0,3·(sharp_abs − 0,5); album: sharp_abs − 0,5
  + W.expo · expo_term
  + W.aes · (aes − 0,5)
  + W.cut · cut + W.intr · intruder + W.occl · occluded     # trọng số âm
  + W.kind[kind]
```
Thứ tự sắp trong nhóm nhỏ: `(có_fault, −q, phash)`.

**Trọng số khởi đầu (prior):**
| size | face | expr | gest | group | pcov | sharp | expo | aes | cut | intr | occl |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1,8 | 1,2 | 0,9 | 0,35 | 0,8 | 0,6 | 0,9 | 0,5 | 0,6 | −0,8 | −0,9 | −0,6 |

Lý do: size nặng nhất (người dùng nhấn mạnh) nhưng nhờ cổng, ảnh to mà nhắm mắt chỉ còn ~35–60% điểm size; một ảnh xa hơn nhưng cười, mở mắt bù được chênh size ~0,3–0,4; người lạ và cắt khung đủ nặng để lật chênh size ~0,25. `pcov` 0,6 là prior **chưa đo**.

Độ nhạy (D1): với size 0 → 4,0 và face 0,6 → 2,0, cả 8 cặp mâu thuẫn có đáp án rõ đều đúng. Cấu trúc (cổng, luật chặn, mặt chính đúng) quyết định các ca khó, không phải con số trọng số.

### 5.6 Điểm album `q01`
- `q01 = clip((q_pha − p5)/(p95 − p5), 0, 1)` trên album; p5/p95 không phụ thuộc thứ tự.
- Ảnh có `fault`: `q −= 2,0` **trước** khi chuẩn hoá.
- Biến thể cần A/B trên tập kiểm định (E7): `q01 = 0,5·hạng + 0,5·tuyến_tính`. Phân vị thuần bị loại (xoá độ lớn: ảnh tuyệt đẹp chỉ hơn ảnh khá 1/|U|).
- Cờ `close`: hai ảnh cùng nhóm nhỏ chênh |Δq01| < `CLOSE_MARGIN` (khởi đầu 0,05 trên thang q01) → "khó chọn", lọc mạnh mức 1 hiện cả hai, Top-N giải thích "gần hoà với X".

### 5.7 Luật chặn: `flags()` — một hàm, hai cấp
| Cấp | Điều kiện | Lọc mạnh | Top-N |
|---|---|---|---|
| `fault` | mờ tuyệt đối (`subject_sharpness < SINGLE_BLUR = 4,5`); mờ hơn hẳn trong nhóm nhỏ ≥ 2 ảnh (`drop ≥ DROP_BLOCK = 1,0`); phơi sáng hỏng (`exposure_abs < 0,35` **và** lệch pha > 0,10 hoặc `clip_hi > 5%`); người lạ chen tiền cảnh (tuyệt đối, hoặc tương đối khi nhóm ≥ 3) | không bao giờ thắng trong nhóm nhỏ nếu nhóm còn ảnh không lỗi | **R1**: nếu nhóm nhỏ còn ảnh không lỗi → xếp cuối thứ tự (cổng cứng) |
| `reject` | `junk`; **hoặc** (`fault` **và** không mặt **và** không thân) | khu "Ảnh lỗi"; chỉ bỏ hẳn khi bật ô "Bỏ luôn ảnh lỗi" (mặc định tắt) | **R2**: xếp cuối thứ tự |
| ngoại lệ | ảnh `fault`/`reject` là ảnh **duy nhất** của một chuỗi có người chính | hạ xuống `fault`, giữ ở mức 1–2, gắn cờ | **R3**: phạt mềm `−0,5` trên q01 |

Ví dụ D1: `fault`: 060109 (mờ hơn hẳn 060144), 062935, 061607, 062003/062008 (chạy theo, mờ). `reject`: 061950_006, 063512, 065021, 062951. Ảnh đêm thật không bị chặn chỉ vì tối.

### 5.8 Lời giải thích
`explain(winner, other, context)` ghép từ hiệu số từng phần (ngưỡng 0,15): tối đa 3 lý do cộng, 2 lý do trừ. Ví dụ đã chạy: *"Chọn 063054(0); hơn 063125(0) nhờ biểu cảm cười, cử chỉ (vẫy/giơ tay), mặt rõ (dù kém hơn: chủ thể to/gần, độ nét)"*. Lọc mạnh ("ảnh thay thế") và Top-N ("đã có ảnh đại diện") gọi **cùng** hàm này. Rê chuột hiện thanh từng tiêu chí, xanh/đỏ theo dấu đóng góp.

---

## 6. Tính năng 1: Lọc mạnh hơn

### 6.1 Ba mức
| Mức | Tên (UI) | Mô tả hiển thị | Ngân sách mỗi chuỗi (k = số nhóm nhỏ) | D1 (P-C, q proxy) |
|---|---|---|---|---|
| 1 | **Gọn** | "Mỗi nhóm nhỏ giữ 1 ảnh" | k | 213/252, mất 0 chuỗi |
| 2 | **Mạnh** (mặc định đề xuất) | "Mỗi chuỗi giữ vài ảnh tiêu biểu" | **tối đa** ⌈√k⌉ (1→1, 2–4→2, 5–9→3, 10–16→4) | 177/252, mất 5 chuỗi (2 đám đông xa, 1 đường trống) |
| 3 | **Rất mạnh** | "Mỗi chuỗi chỉ giữ 1 ảnh, có thể bỏ sót người" (cảnh báo cam) | 1 | 120/252, mất 20 chuỗi |
Mốc của con người trên D1: 152 (1/nhóm nhỏ), ~120–130 (tuỳ chuỗi), 99 (1/chuỗi), không mất ai.

Không có thanh trượt θ/τ trên giao diện; θ chỉ ở mục "Nâng cao".

### 6.2 Thuật toán chọn
1. Trong mỗi nhóm nhỏ, xếp hạng bằng `score(context="subgroup")`: `(fault, −q, phash)`. Ảnh đầu = `best`.
2. Mỗi chuỗi gọi `rank_album(scope=chuỗi, budget=b)` (cùng hàm với Top-N, §7) với đơn vị phủ: nhóm nhỏ, người chính, hướng ảnh; điểm ảnh = `q01` (thang album). Luật thứ tự: ảnh hạng r của một nhóm nhỏ chỉ là ứng viên khi ảnh hạng r−1 đã được chọn.
3. **Sàn chất lượng cho ảnh thứ 2, 3… của chuỗi (mức 2):** chỉ giữ khi `q01 ≥ phân vị 30 của album` **hoặc** `q01 ≥ q01(ảnh đầu của chuỗi) − 0,15`. Số ảnh giữ vẫn dự đoán được ("tối đa 3").
4. Ảnh `stage1_manual` không bao giờ tự bị bỏ; được tính vào ngân sách; nếu vượt ngân sách thì giao diện ghi "chuỗi này có 3 ảnh bạn đã chọn tay".
5. Mọi ảnh bị bỏ có `replaced_by`, `p_same` (= `p_sub` hoặc `p_seq` với ảnh thay thế) và lý do tiếng Việt.

### 6.3 Ca mơ hồ: an toàn trước, hỏi đúng chỗ
- **Tự bỏ** chỉ khi `p_same ≥ 0,7` (mức 1), `≥ 0,5` (mức 2), `≥ 0,3` (mức 3). Dưới ngưỡng thì **giữ** và đưa cặp vào hàng đợi **"Cần bạn xem: có phải cùng người/cùng lúc?"**.
- Hàng đợi: chỉ cặp láng giềng gần nhất của mỗi ảnh, `p ∈ [0,3; 0,7]`, xếp theo `|p − 0,5|` tăng dần, 20–30 cặp mỗi lượt (~2–3 phút). D1: 208 cặp mơ hồ → 55 cặp láng giềng gần nhất, 33 trong đó thật sự cùng chuỗi theo nhãn (đáng hỏi).
- Ba nút: *Cùng, bỏ bớt* / *Khác, giữ cả hai* / *Bỏ qua*. Câu trả lời thành must-link/cannot-link, gom lại tức thì, Top-N tự chạy lại (< 1 s), và lưu vào `learn.py` category `s2_pair`.
- Có nút "Khôi phục tất cả". "Bỏ" chỉ nghĩa là không chép ra thư mục đầu ra.

---

## 7. Tính năng 2: Chọn N ảnh đẹp

### 7.1 Đầu vào
Toàn bộ đầu ra tầng 1 (U), cấu trúc §4, điểm §5, cờ §5.7, N (số hoặc %), ghim, không lấy. Hộp kiểm "Chỉ chọn trong ảnh đã lọc mạnh" (dùng đúng mức người dùng đang xem; báo nếu N > |K|).

### 7.2 Hàm mục tiêu (submodular đơn điệu, tham lam đạt (1 − 1/e))
```
G(S) = Σ_{j∈S} q*(j) − Σ_{j∈S} pen_R3(j)
     + λ·[ w_seq·Σ_{mảnh chuỗi c} imp(c)·φ(|S∩c|) + w_sub·Σ_{nhóm nhỏ} φ(|S∩·|)
          + w_per·Σ_{người chính p} φ_p(S) + w_pha·Σ_{pha h} imp(h)·ψ_h(|S∩h|)
          + w_ori·Σ_{(nhóm nhỏ, hướng)} φ(|S∩·|) ]
     + λ_fl·(1/|U|)·Σ_{i∈U} max_{j∈S} sim(i, j)

φ(k)   = Σ_{t=1..k} 1/t²          (ảnh 1 được 1; ảnh 2 được 0,25; ảnh 3 được 0,11)
ψ_h(k) = φ(k) với hạn mức mềm tỉ lệ √|h| (pha đông được nhiều suất hơn, không tuyến tính)
φ_p(S) = Σ_{j∈S có p} 1/(số người chính trong j) theo bậc giảm dần   (ảnh nhóm không được thưởng người quá nhiều lần)
imp(c) = 0,5 + 0,5·max q01 của ảnh KHÔNG lỗi trong c     (chuỗi chỉ có ảnh lỗi không đòi suất)
q*(j)  = q01(j) + γ·r_sub(j) + 0,1·[stage1_manual(j)]
r_sub  = hạng của j trong nhóm nhỏ theo score(context="subgroup"), chuẩn về [−1, 0]
sim    = max(p_sub, 0,5·p_seq); cặp cấm nối có sim = 0       (KHÔNG dùng CLS thô)
mảnh chuỗi: chuỗi cắt tại weak_links (sai lệch theo hướng an toàn)
```
**Giá trị khởi đầu:** `λ = 1,0` (thanh trượt 0..2), `w_seq = 3,0`, `w_sub = 1,5` (hai giá trị này đã chạy trên nguyên mẫu), `w_per = 1,0`, `w_pha = 0,5`, `w_ori = 0,3`, `λ_fl = 0,1`, `γ = 0,1`, `pen_R3 = 0,5` (các giá trị sau **chưa đo**, chọn trên tập kiểm định).

### 7.3 Thuật toán
```
1. Bỏ ảnh "không lấy". Thêm ảnh ghim vào S trước (thứ tự theo G). Số ghim > N → báo lỗi tiếng Việt.
2. Lazy greedy: mỗi bước j = argmax ΔG(j | S) trong tập ứng viên, ghi thứ tự, ΔG và thành phần đóng góp lớn nhất.
   Ứng viên: ảnh hạng r của nhóm nhỏ chỉ được xét khi ảnh hạng r−1 đã chọn.
3. Cổng: R1, R2 chỉ được xét khi mọi ảnh khác đã chọn (xếp cuối); R3 chịu pen_R3.
4. Phá hoà: (ΔG, q01, phash). Không bao giờ dùng đường dẫn/tên/thứ tự.
5. Kết quả = thứ tự xếp hạng R toàn album. Top-N = R[:N].
```
Tính chất: **lồng nhau** (Top-100 ⊂ Top-150 ⊂ Top-200), kéo N chỉ thêm/bớt ở cuối. Hành vi tự nhiên: trước hết mỗi chuỗi quan trọng nhận ảnh tốt nhất; sau đó nhóm nhỏ khác hậu cảnh nhận ảnh thứ 2; rồi người chính còn thiếu; một ảnh rất đẹp vẫn vượt lên vì q01 và phần thưởng cùng thang. Chi phí < 1 s với |U| ≤ 2.000.

### 7.4 Xử lý theo N
| Trường hợp | Hành vi | Thông báo |
|---|---|---|
| N ≥ \|U\| | Trả toàn bộ trừ R1/R2; chỉ thêm chúng nếu N đòi | "Album chỉ còn 252 ảnh sau bước lọc trùng; đã giữ 247, bỏ 5 ảnh lỗi." |
| N ≥ số nhóm nhỏ | Mỗi nhóm nhỏ ≥ 1; phần dư theo q và biến thể (người khác, hướng khác) | — |
| số chuỗi ≤ N < số nhóm nhỏ | Mỗi chuỗi quan trọng ≥ 1; phần dư theo nhóm nhỏ, người, pha | — |
| N < số chuỗi | Chọn theo imp + phủ người + pha; **liệt kê người chính không có ảnh** (gom theo người, không theo chuỗi máy vì chuỗi máy có thể bị chẻ quá) | "Với 60 ảnh, khoảng 39 chuỗi (ước tính) không có ảnh. Người chưa có ảnh: 5 ▸" |
| N < số người chính | Ưu tiên ảnh có nhiều người chính cùng lúc (ảnh nhóm) | "N nhỏ hơn số người chính; ưu tiên ảnh nhóm" |
| N rất nhỏ (≤ 20) | Như trên + hạn mức pha để có "mở đầu, giữa, kết" | — |
| Theo % | N = round(p·\|U\|) | — |

### 7.5 Ghim, không lấy, đổi
- **⇄ Đổi:** hiện ảnh cùng nhóm nhỏ, rồi cùng chuỗi, kèm chênh từng tiêu chí; hoán 1–1, giữ N, không chạy lại toàn bộ.
- **✕ Không lấy:** bỏ ảnh, giữ S còn lại, thêm ảnh có ΔG lớn nhất; báo "đã thay bằng ảnh Y".
- **⭐ Ghim:** vào S trước.
- Ảnh chọn tay tầng 1: +0,1 trên q01, **không** ép. Hộp kiểm "Luôn lấy ảnh tôi đã chọn tay" (mặc định tắt) biến chúng thành ghim.

### 7.6 Lý do hiển thị
Mỗi ảnh chọn: 1–3 lý do từ thành phần ΔG lớn nhất và cột ma trận nổi bật ("Ảnh đẹp nhất của chuỗi: chủ thể to, cười, nét" / "Thêm hậu cảnh khác của cùng chuỗi" / "Người này chưa có ảnh nào khác"). Ảnh không chọn: "Đã có ảnh đại diện: X (hơn: mắt mở, nét hơn)".

### 7.7 Nhất quán với lọc mạnh
Hai tính năng dùng chung cấu trúc, `score`, `flags`, `phase`, `rank_album`; chỉ khác quy tắc dừng (ngân sách mỗi chuỗi so với N toàn album). Ràng buộc kiểm:
- Mức 1: ảnh đầu tiên Top-N lấy từ mỗi nhóm nhỏ = `best` của lọc mạnh (bảo đảm bởi luật thứ tự).
- Top-N với N = |K_mức| trùng K_mức: **≥ 90% (mức 1), ≥ 80% (mức 2)**, mức 3 chỉ báo cáo. Đo trên D1 (q proxy): 93% / 86% / 75%. Mức 3 thấp hơn là có chủ đích: Top-N cho chuỗi đẹp nhận ảnh thứ 2 trước khi chuỗi kém nhận ảnh thứ 1.
- Cổng an toàn: khi N ≥ |K(mức 3)|, mọi chuỗi có ảnh ở K(mức 3) phải có ảnh trong Top-N, trừ các chuỗi thuộc 10% imp thấp nhất.

---

## 8. Bảng tình huống → hành vi

(Mức: M1 Gọn, M2 Mạnh, M3 Rất mạnh. "D1" = quan sát trên album phát triển với nguyên mẫu.)

| # | Tình huống (ví dụ D1) | Hành vi thiết kế | D1 |
|---|---|---|---|
| 1 | Một người chạy từ xa lại gần, hậu cảnh đổi (chuỗi A: 063054(0), 063054, 063121, 063123(0), 063125(0)) | 1 chuỗi, mỗi hậu cảnh 1 nhóm nhỏ. M1: 1/hậu cảnh; M2: 2; M3: 1. Ảnh gần nhất **không** tự thắng khi mờ/nhắm mắt | Máy chẻ 5 nhóm nhỏ, nối yếu (0,34) → M3 còn 2 ảnh (lệch an toàn). Ma trận chọn 063054(0) (gần, vẫy, cười) |
| 2 | Hai người chạy cùng nhau, đổi hậu cảnh (chuỗi B: 064409(0)+064409 / 064410+064411+064412) | 1 chuỗi, 2 nhóm nhỏ, M2 giữ 2. Trong nhóm 1: 064409(0) thắng 064409 (người lạ sát mép + cắt khung) | Đúng ở M1/M2. **Sai ở M3 và Top-N@100** do gộp với hai người đồng phục giống → bắt buộc `person_ids` |
| 3 | Chụm tay thành vòng, chụp từ dưới (chuỗi C: 060144, 060107, 060109 rất mờ) | 060144 thắng; 060109 là `fault` | Đúng |
| 4 | Cùng chỗ, khác người (máy đứng yên ở một góc phố, nhiều người chạy qua) | Cấm nối khi rõ khác người; cảnh giống mà người không chắc thì không nối; ảnh duy nhất của một người không bị bỏ ở M1–M2 | Phần lớn đúng; mất chủ yếu ở "đám đông xa" (mặt < 0,1% khung) |
| 5 | Cùng hoạt động, khác người (giãn cơ từng người) | Mỗi người một chuỗi | M1/M2 giữ đủ 5 người; M3 có thể gộp nhầm (đồng phục) |
| 6 | Cùng người, khác địa điểm (nhóm bạn chụp ở 11 chỗ) | 1 chuỗi, mỗi chỗ 1 nhóm nhỏ; M2 giữ √k (3–4); M3 giữ 1 **kèm cảnh báo** "chuỗi này có 8 cảnh khác nhau" | Đúng |
| 7 | Ảnh nhóm, thêm/bớt vài người (053603 / 053605) | Khác tập người to trong khung → khác nhóm nhỏ; trong nhóm nhỏ ưu tiên ảnh đủ người hơn (`people_cov`) trừ khi có người nhắm mắt | Ma trận chọn 053603 (053605 mờ hơn, người chính nhìn xuống) |
| 8 | Ảnh tập thể đông (≥ 6 mặt) | Luật đông người: chỉ gộp khi gần như cùng khung; chấm bằng `group_ok` | Ảnh đông khác nhau được giữ riêng đúng |
| 9 | Khởi động tập thể, khác động tác | Khác động tác → khác nhóm nhỏ. Thử nghiệm E10: nối ảnh đông cùng pha, `t_cell ≥ 0,75` thành **chuỗi** để M2 giữ ~3–5 | Hiện giữ 10/11 ở M2 (thừa, an toàn) |
| 10 | Cùng cảnh, ảnh ngang và dọc | Hai nhóm nhỏ, có thể cùng chuỗi; `w_ori` thưởng nhẹ | Đúng |
| 11 | Chạy theo, chụp sau lưng, mờ (062003–062010) | Loại `thân`; ảnh mờ hơn hẳn là `fault`; giữ 062010 | Cần nhánh `thân` |
| 12 | Chụp nhầm mặt đường (061950_006, 063512) | `reject`, không bao giờ là "tốt nhất", xếp cuối Top-N | Ma trận xếp hạng 248, 246/252 |
| 13 | Đường trống, toàn cảnh, không người | Loại `cảnh`, gom theo cảnh chặt; giữ ≥ 1 ảnh cảnh mỗi pha (phủ pha) | 1 chuỗi đường trống mất ở M2 |
| 14 | Người lạ chen tiền cảnh (064409, 065021) | `intruder` trừ điểm; tiền cảnh lớn → `fault`; ảnh duy nhất thì giữ kèm cờ | 064409(0) thắng 064409 |
| 15 | Ảnh đêm thiếu sáng | Sáng/nét chỉ so trong nhóm nhỏ và theo pha; không ngưỡng tuyệt đối; Top-N phủ pha | Top-N@100 có 15 ảnh tối (Top-Q: 4) |
| 16 | Chủ thể rất nhỏ, xa (67/252 ảnh mặt < 0,1%) | Đặc trưng người yếu → tách; chỉ nối khi `t_cell ≥ 0,9` và cùng màu áo | Nguồn mất chính ở M2 (2–3 ca) |
| 17 | Ảnh chọn tay ở tầng 1 | Lọc mạnh không tự bỏ; Top-N +0,1 | Theo thiết kế |
| 18 | Chuỗi chỉ có 1 ảnh (41% chuỗi nhãn) | Luôn giữ, trừ khi `reject` **và** bật "Bỏ luôn ảnh lỗi". Thanh mức hiện "mức này giảm thêm tối đa khoảng X ảnh" | Theo thiết kế |
| 19 | Cùng người ở hai lượt khác cảnh hẳn | 2 chuỗi hoặc 2 nhóm nhỏ; không gộp xuyên lượt chỉ vì SFace | Theo thiết kế |
| 20 | Ảnh cận mặt/chân dung chen giữa chuỗi chạy (063125(0)) | Cỡ đổi 3–5 lần: nối bằng SFace/ngoại hình, không bằng t_cell | Cần kiểm |
| 21 | Vật là chủ thể (huy chương, đồng hồ, giày, số áo) | Loại `cảnh`, gom cảnh chặt, không cấm nối "khác người" | Chưa có ca rõ |
| 22 | Người chính quay lưng suốt chuỗi | Loại `thân`; nối bằng ngoại hình + màu; cấm nối SFace không áp dụng | Theo thiết kế |
| 23 | Ảnh chụp màn hình/ảnh ghép/ảnh đã chỉnh (album điện thoại) | Tự thành nhóm nhỏ riêng | Kiểm trên album điện thoại |
| 24 | Đồng phục (CLB, áo cưới, áo dài) | Tin màu theo album (§4.2 mục 5); cấm nối SFace khi mặt đủ to; giai đoạn 2 re-ID | Nguồn gộp nhầm chính |
| 25 | Album gần như toàn ảnh nhóm (cưới, sự kiện CLB) | Thưởng người chia theo số người trong ảnh (φ_p) | Kiểm trên album khác thể loại |
| 26 | Pha chỉ có ảnh xấu (đêm nhiễu) | ψ_h nhân imp(h): không lấy ảnh lỗi chỉ để phủ pha | Theo thiết kế |
| 27 | Hai ảnh gần hoà trong nhóm nhỏ (064411/064412; 063024/063025) | Cờ `close`: M1 hiện cả hai; Top-N giải thích "gần hoà" | B2: 064411 > 064412, chênh nhỏ |
| 28 | Tầng 1 bị phân tích/duyệt lại sau khi chạy tầng 2 | Đánh dấu "cũ" theo `stage1_fingerprint`, giữ ghi đè theo id | Theo thiết kế |

---

## 9. Giao diện, CLI, xuất kết quả

### 9.1 Web (tiếng Việt)
**Trang chủ, khối "Lọc thêm"** (chỉ hiện khi tầng 1 xong; chạy nền bằng cơ chế `job` + `/api/status` sẵn có):
- *Lọc mạnh hơn*: thanh 3 nấc Gọn / Mạnh / Rất mạnh, mỗi nấc hiện ngay "còn X / 252 ảnh" và "giảm thêm tối đa khoảng Y ảnh"; ô "Bỏ luôn ảnh lỗi" (tắt).
- *Chọn N ảnh đẹp*: ô "Chọn [100] ảnh đẹp nhất", nút nhanh 50 / 100 / 200 / 30%; thanh "Ưu tiên ảnh đẹp ◄──●──► Ưu tiên đủ chuỗi" (λ); hộp kiểm "Mỗi người chính ít nhất 1 ảnh" (bật), "Giữ 1 ảnh cảnh mỗi phần" (bật), "Chỉ chọn trong ảnh đã lọc mạnh" (tắt), "Luôn lấy ảnh tôi đã chọn tay" (tắt).
- Dòng tóm tắt: **"Đã chọn 100/252 ảnh · có ảnh ở 92/120 chuỗi (ước tính) · 41/43 người chính · 5 người chưa có ảnh ▸"**.

**Trang `series.html`** (dùng chung cho hai tính năng, chuyển chế độ xem):
- Mỗi chuỗi một hàng; nhóm nhỏ ngăn bằng vạch; nối yếu hiện vạch đứt + biểu tượng cảnh báo.
- Ảnh giữ/chọn: viền xanh (+ số hạng ở Top-N); ảnh bỏ: mờ, mũi tên tới ảnh thay thế.
- Rê chuột: thanh tiêu chí, lý do, "đã có ảnh đại diện X".
- Nút: ⭐ Ghim · ✕ Không lấy · ⇄ Đổi (Top-N); bấm để giữ ↔ bỏ / đổi đại diện (lọc mạnh).
- Thanh trượt N ngay trên trang (nhờ lồng nhau, không chạy lại).
- Bộ lọc xem: "chỉ ảnh giữ", "chuỗi/người không có ảnh", "ảnh lỗi", "khó chọn".
- Hàng đợi "Cần bạn xem" ở đầu trang (lọc mạnh).
- Bộ đếm "Đang giữ X ảnh"; nút "Khôi phục tất cả".

### 9.2 API (Flask)
`POST /api/refine {level, drop_rejects}` · `POST /api/topn {n | pct, balance, options}` · `GET /api/series?view=filter|topn` · `POST /api/refine/edit {keep|drop|swap_best}` · `POST /api/refine/pair {a, b, answer}` · `POST /api/topn/edit {pin|ban|swap}` · `POST /api/export {stage: "filter"|"topn"}`.

### 9.3 CLI
```
python -m culler refine <thư-mục> [--level 1|2|3] [--drop-rejects]
python -m culler topn   <thư-mục> --n 100 | --pct 30 [--balance 1.0]
python -m culler export <thư-mục> --stage filter|topn [--out <thư-mục-đầu-ra>]
```

### 9.4 Xuất
- Mặc định ra thư mục **riêng**: `<thư mục>_loc_manh`, `<thư mục>_top<N>`. Nếu người dùng trỏ vào thư mục xuất của tầng 1 thì hỏi lại (export hiện xoá bản chép cũ không còn trong tập chọn).
- `report.csv` thêm cột: `series`, `subgroup`, `person`, `phase`, `kind`, `q01`, `fault`, `reject`, `replaced_by`, `p_same`, `stage2_decision`, `stage2_reason`, `topn_rank`, `topn_selected`, `topn_reason`.

---

## 10. Cấu hình: `culler/data/stage2_defaults.json` (có phiên bản)

| Khoá | Giá trị đầu | Dùng ở |
|---|---|---|
| `CENTER_X` | (0,1; 0,9) | main_subjects |
| `MAIN_FACE_RATIO` | 0,5 (chọn) / 0,6 (giữ) | main_subjects |
| `FACE_MIN_PX`, `FACE_SFACE_PX`, `CONF_PX` | 40, 100, (40, 120) | ma trận, cấm nối |
| `K_NEIGHBORS` | 40 | đồ thị ứng viên |
| `THETA_SEQ`, `THETA_SUB` | 0,2; 0,4 | gom cụm |
| `WEAK_LINK` | 0,5 | weak_links |
| `CANNOT_LINK_SFACE`, `CANNOT_LINK_COLOR`, `COLOR_TRUST_MEDIAN` | 0,25; 0,30; 0,6 | cấm nối |
| `CROWD_FACES`, `CROWD_TCELL`, `NOPERSON_TCELL`, `ORIENT_MULT` | 6; 0,88; 0,85; 0,5 | ràng buộc cặp |
| `AUTODROP_P` | {1: 0,7; 2: 0,5; 3: 0,3} | lọc mạnh, hàng đợi |
| `QUEUE_BAND`, `QUEUE_MAX` | [0,3; 0,7]; 30 | hàng đợi |
| `LEVEL_BUDGET` | {1: "k", 2: "ceil_sqrt_k", 3: 1} | lọc mạnh |
| `L2_FLOOR_PCT`, `L2_FLOOR_MARGIN` | 30; 0,15 | sàn mức 2 |
| `SH_SCALE` | mặt 0,8; toàn ảnh 1,3 | ma trận |
| `DROP_BLOCK`, `SINGLE_BLUR`, `EXPO_BAD` | 1,0; 4,5; 0,35 | flags |
| `PHASE_COEF`, `PHASE_MIN`, `PHASE_K_MAX` | 0,6; 8; 8 | pha |
| `CLOSE_MARGIN` | 0,05 (q01) | cờ khó chọn |
| `W` (ma trận) | bảng §5.5 + `kind_*` = 0 | ma trận |
| `W_FLOOR` | size ≥ 0,8; face ≥ 0,5; intruder ≤ −0,5 | học |
| `LAMBDA`, `W_SEQ`, `W_SUB`, `W_PER`, `W_PHA`, `W_ORI`, `LAMBDA_FL`, `GAMMA`, `PEN_R3`, `STAGE1_BONUS` | 1,0; 3,0; 1,5; 1,0; 0,5; 0,3; 0,1; 0,1; 0,5; 0,1 | Top-N |
| `PHI` | "inv_sq" (1/t²) | Top-N |
Mục "Nâng cao" của giao diện chỉ đọc/ghi file này (bản sao người dùng ở `~/.photo-culler/stage2.json`). Mỗi lần chạy ghi `params` vào session.

---

## 11. Học từ người dùng (`learn.py`, category mới)

| Category | Nguồn thao tác | Học gì |
|---|---|---|
| `s2_pair` | hàng đợi "Cần bạn xem" | mô hình cặp p_sub/p_seq (nhị phân) |
| `s2_pick` | đổi ảnh đại diện nhóm nhỏ (lọc mạnh); ⇄ Đổi trong cùng nhóm nhỏ (Top-N) | W ma trận, ngữ cảnh `subgroup` |
| `s2_global` | Top-N không lấy X / thêm Y, **chỉ khi X, Y cùng chuỗi** (không có chuỗi thì cùng pha) | W ma trận, ngữ cảnh `album` |
| `s2_set` | cả bộ Top-N người dùng sửa so với bộ máy | λ, w_u, φ (theo Tschiatschek 2014) |
- Mô hình: logistic theo cặp trên vector `parts` (không trên đặc trưng thô) → giữ cổng và nhánh, chỉ học hệ số; ràng buộc dấu; kéo L2 về prior (λ giảm dần theo số nhãn); sàn `W_FLOOR`; học lại sau mỗi 10 nhãn.
- Cá nhân hoá: `w = w_chung + δ_người_dùng`, phạt L2 trên δ.
- Không trộn với category `people` của tầng 1 (khác bài toán).
- Album khoá **không bao giờ** được đưa vào học (đánh dấu bằng hash thư mục).
- Bảo vệ R1: vector không có thời gian, tên file; test xáo/đổi tên.

---

## 12. Đánh giá khách quan

### 12.1 Chia dữ liệu theo album
- **Phát triển** (được xem, chỉnh): D1 và các album đã dùng trước đó. D1 **không bao giờ** được làm album khoá.
- **Kiểm định** (chỉ xem số tổng, dùng chọn tham số).
- **Kiểm khoá** (không ai xem kết quả trong lúc phát triển; chạy **một lần** ở mốc phát hành; số lần chạy khoá được ghi lại). Album khoá đã "mở" để sửa lỗi chuyển sang phát triển và phải thay bằng album mới.
- MVP: ≥ 6 album phát triển/kiểm định + **4 album khoá** khác thể loại (cưới, sân khấu, thể thao/chạy, ảnh điện thoại đời thường). Tối thiểu tuyệt đối để phát hành thử: 2 album khoá (báo cáo khoảng tin cậy rộng). Giai đoạn 2: ≥ 15 album, ≥ 6 khoá (đủ phát hiện hiệu 5 điểm % với độ mạnh 80%).

### 12.2 Giao thức gắn nhãn (một lần mỗi album, phục vụ cả ba phần)
Gắn trên **đầu ra tầng 1**, bằng trang gắn nhãn cục bộ trong web app, **trước** khi người gắn thấy bất kỳ đầu ra nào của tầng 2. Công cụ không hiện điểm hay nhóm của máy. Nhãn chỉ chứa tên file, lưu ngoài repo (`~/.photo-culler/eval/`).

| Bước | Việc | Thời gian (~250 ảnh) | Dùng cho |
|---|---|---|---|
| L1 | Chấm sao: ★★★ "phải có khi giao khách", ★★ "nên có", ★ "được", ✕ "loại" (phím 0–3), ảnh **xáo ngẫu nhiên** | 12–15 phút | Top-N mọi N, ảnh lỗi, M-q1 |
| L2 | Gom chuỗi rồi chia nhóm nhỏ; mỗi chuỗi mức quan trọng 1–3 | 20–30 phút | lọc mạnh, phủ |
| L3 | Mã người chính (A, B, C…, không tên) cho chủ thể của mỗi ảnh | ~15 phút | phủ người |
| L4 | Trong mỗi nhóm nhỏ ≥ 2 ảnh chọn 1 ảnh tốt nhất + ô tick lý do (mắt, mờ, che mặt, người lạ, biểu cảm, cắt khung, khác); ảnh **xáo** | ~10 phút | chọn trong nhóm |
| L5 (tuỳ chọn) | Tự chọn bộ 100 ảnh | ~20 phút | đối chứng |
- Thứ tự hiện ở L2/L3: mặc định xếp theo **độ giống nội dung**, không theo giờ (chờ người dùng quyết, mục 15). Máy không bao giờ đọc thứ tự này.
- **Tập khoá chỉ dùng nhãn của người dùng.** Nhãn của agent (như nhãn nháp D1) chỉ dùng phát triển, và chỉ khi người dùng cho agent xem ảnh.
- Đồng thuận: trên 1 album, người dùng chấm L1 lại sau ≥ 1 tuần → Cohen κ có trọng số (trần trên khả dĩ của máy).

### 12.3 Chỉ số
**Chọn N** (tại N = 20/40/60% |U| và 50/100/200 nếu ≤ |U|):
| Mã | Định nghĩa |
|---|---|
| **M1** (chính) | Phủ chuỗi có trọng số: Σ imp của chuỗi L2 có ≥ 1 ảnh được chọn / Σ imp (chỉ chuỗi có ảnh ≥ ★) |
| **M2** (chính) | Giữ ★★★: \|S ∩ ★★★\| / min(N, \|★★★\|) |
| M3 | Sao trung bình của S; nDCG@N |
| **M4** (ràng buộc) | Số ảnh ✕ bị chọn |
| M5 | Phủ người chính L3; tỉ lệ tối đa max_p \|S∩p\|/\|S\|; Gini |
| M6 | Ảnh thừa cùng nhóm nhỏ (khi N ≤ số nhóm nhỏ) |
| M7 | Đúng ảnh tốt nhất (so L4) |
| M8 | Phủ pha |
| **M9** (quyết định) | Ưa thích mù cấp bộ: người dùng so 2 bộ N ảnh (trái/phải ngẫu nhiên, không biết máy nào), % thắng + khoảng tin cậy nhị thức |
| M10 | Công sửa khi dùng thật: số lần đổi/không lấy/ghim trên 100 ảnh, thời gian |

**Lọc mạnh:**
| Mã | Định nghĩa |
|---|---|
| F1-a | B-cubed P/R/F1 của chuỗi và nhóm nhỏ so L2; **lỗi nặng** = gộp 2 người chính khác nhau vào một nhóm nhỏ, đếm riêng |
| F1-b | Nhóm nhỏ/chuỗi có ảnh ≥ ★★ trong U nhưng không còn ảnh nào |
| F1-c | Tỉ lệ giảm \|K\|/\|U\| theo mức |
| F1-d | Đúng ảnh tốt nhất (như M7) |
| F1-e | Ảnh ★★★ bị bỏ |
| F1-f | Đường cong F1-b theo F1-c |
| **F1-g** (an toàn) | Chuỗi có người chính bị mất hẳn ở từng mức, tách người gần / người xa (mặt < 0,1% khung) |

**Ma trận:** M-q1 = độ chính xác theo cặp của q01 trên cặp cùng pha khác sao (L1), báo riêng **cặp mâu thuẫn tiêu chí**; M-q2 = top-1 trong nhóm nhỏ so L4; M-q3 = phân tích lỗi theo lý do L4 ↔ tiêu chí đóng góp lớn nhất.

**Baseline bắt buộc trong mọi báo cáo:** Top-Q thuần; MMR trên CLS; ngẫu nhiên phân tầng theo chuỗi máy (cận dưới); oracle chuỗi theo L2 + q (cận trên phần phủ); cho M-q2 thêm "ngẫu nhiên" và "chủ thể to nhất". Khoảng tin cậy bằng bootstrap theo album (trong album theo chuỗi).

### 12.4 Tiêu chí chấp nhận (chốt TRƯỚC khi code; đo trên tập khoá)
| # | Tiêu chí | Ngưỡng |
|---|---|---|
| A1 | Bất biến: xáo thứ tự, đổi tên ngẫu nhiên, xoá `timestamp` → `series`, `subgroup`, `items`, `filter.keep`, `topn.order` y hệt | 100% (mọi commit) |
| A2 | F1-g chuỗi có người chính bị mất | ≤ 1% ở M1; ≤ 3% ở M2; M3 chỉ được để **mặc định hiện không cảnh báo** khi ≤ 5% |
| A3 | F1-a lỗi nặng (2 người chính khác nhau trong một nhóm nhỏ) | ≤ 1% số nhóm nhỏ |
| A4 | F1-e ảnh ★★★ bị bỏ ở M2 | ≤ 1 mỗi album |
| A5 | Top-N so Top-Q tại N = 40% \|U\|: M1 | ≥ +15 điểm % |
| A6 | M2 giữ ★★★ so Top-Q | không giảm quá 3 điểm % |
| A7 | M4 ảnh lỗi bị chọn (khi N < số ảnh không lỗi) | ≤ 1 mỗi album |
| A8 | M5 tỉ lệ tối đa một người chính | ≤ 15% (trừ album chân dung một người) |
| A9 | M9 ưa thích mù so Top-Q | ≥ 65%, cận dưới KTC 95% > 50% |
| A10 | M-q2 top-1 trong nhóm nhỏ | ≥ baseline "chủ thể to nhất" + 10 điểm % |
| A11 | M-q1 trên cặp mâu thuẫn tiêu chí | ≥ 75% |
| A12 | Nhất quán §7.7 | ≥ 90% (M1), ≥ 80% (M2); cổng an toàn đạt |
| A13 | Hiệu năng (CPU 4 nhân) | lần đầu tầng 2 ≤ 0,5 s/ảnh thêm; đổi mức/đổi N < 1 s; album 2.000 ảnh chạy được |
| A14 | Hồi quy hành vi trên D1 (không dùng để tinh chỉnh) | A → 063054(0) được chọn ở M3 và Top-N@60; B có ≥ 1 ảnh ở Top-N@100 khi bật `w_per`; B nhóm 1 chọn 064409(0); C → 060144, 060109 là `fault`; 8/8 cặp mâu thuẫn rõ đúng |
Không đạt A2–A12 trên tập khoá → không phát hành tính năng/mức tương ứng. Không sửa rồi chạy lại khoá trên cùng album.

---

## 13. Số liệu tham khảo trên D1 (nhãn nháp; chỉ so tương đối)

**Gom (đường cong "số ảnh giữ / chuỗi nhãn mất hẳn")**
| Phương án | M1 | M2 | M3 |
|---|---|---|---|
| P-0 chỉ cảnh | 119 / 24 | 59 / 52 | 59 / 52 |
| P-A luật cổng "cùng người" | 153 / 12 | 120 / 21 | 112 / 25 |
| P-B logistic cặp (CV theo chuỗi) | 224 / 0 | 180 / 3 | 140 / 12 |
| **P-C** = P-B + cấm nối + luật đông người (**chọn**) | **213 / 0** | **177 / 5** | 120 / 20 |
| Nhãn người | 152 / 0 | ~125 / 0 | 99 / 0 |

**Chọn N (phủ chuỗi trên 99 chuỗi nhãn)**
| N | Top-Q | P-D + nhóm nhỏ t_cell | **P-D + cấu trúc P-C** | P-D + chuỗi oracle |
|---|---|---|---|---|
| 60 | 27 | 40 | **44** | 60 |
| 100 | 41 | 62 | **69** | 98 |
| 150 | 66 | 79 | **90** | 98 |
| 200 | 83 | 89 | **98** | 98 |
- Ở N = 100: P-D giảm ảnh thừa cùng nhóm nhỏ 26 → 8, ảnh tối được giữ 4 → 15.
- Khoảng cách tới oracle chủ yếu do nhận dạng người (gộp nhầm người ở cấp chuỗi), không do bộ chọn → ưu tiên `person_ids`, rồi re-ID.
- Thêm FL (λ_fl = 0,3) không đổi kết quả ở mọi N: cấu trúc chi phối.

**Ma trận:** 8/8 cặp mâu thuẫn rõ đúng (thứ bậc cứng 5/8, `aes` một mình 4/8). Khớp ảnh tốt nhất của nhãn nháp 47/76 nhóm nhỏ (ngẫu nhiên 34, "to nhất" 51 — nhãn nháp có thiên hướng "to nhất", không dùng để tinh chỉnh; ít nhất 1 lý do trong nhãn nháp đã được kiểm là sai).

**Bất biến:** cả ba nguyên mẫu trùng 100% với 3 thứ tự đầu vào ngẫu nhiên. Lỗi thật đã bắt được: `argsort().argsort()` phụ thuộc thứ tự khi có giá trị bằng nhau → phải dùng `rankdata` + phá hoà `phash`.

---

## 14. Các quyết định kiến trúc (điểm từng bất đồng)

| # | Vấn đề | Chọn | Lý do | Phương án thay thế (khi nào xét lại) |
|---|---|---|---|---|
| Q1 | Tên đơn vị bên trong chuỗi | "nhóm nhỏ" / `subgroup` | Là từ của người dùng; "khoảnh khắc" từng mang hai nghĩa | "khoảnh khắc" nếu người dùng thích hơn (chỉ đổi nhãn UI) |
| Q2 | Ai xếp hạng trong nhóm nhỏ | Chỉ ma trận `score(subgroup)` | Tránh hai màn hình ra hai đại diện khác nhau | Bộ chọn tầng 1 (`pick_features`) vào lại làm một cột nếu A/B có lợi |
| Q3 | Số ngữ cảnh chuẩn hoá | 2 (`subgroup`, `album`); so đại diện trong chuỗi dùng thang album | Ngữ cảnh "chuỗi" không có công thức riêng ngoài thang tuyệt đối | Tách ngữ cảnh `series` nếu cần so sáng theo chuỗi |
| Q4 | Chuẩn hoá q01 | Tuyến tính bền p5/p95 | Giữ độ lớn; bất biến; hai trên ba chuyên gia đề xuất | Trộn 0,5 hạng + 0,5 tuyến tính (E7) |
| Q5 | Lỗi ở Top-N | 3 cấp R1 (cứng) / R2 (cứng) / R3 (mềm −0,5) | Ảnh có ảnh thay thì không cần chọn; ảnh lỗi duy nhất của một người vẫn có cơ hội | `q −= 2,0` thuần mềm |
| Q6 | Người lạ chen | `fault`, không phải `reject` | Người lạ không làm ảnh thành rác | — |
| Q7 | Dừng ở lọc mạnh | Ngân sách ⌈√k⌉ (trần) + sàn chất lượng; không τ trên UI | Dễ đoán, dễ giải thích; τ nhạy thang (59 → 38 ảnh khi τ 0,05 → 0,3) | τ ở "Nâng cao" |
| Q8 | Bộ máy chọn | Một hàm `rank_album`, hai cách dừng | Nhất quán, lồng nhau, ít code | — |
| Q9 | Mức 3 | Có, cùng `rank_album` budget = 1, nhãn "có thể bỏ sót người" + cảnh báo cam, không mặc định | Người dùng thích phương án "1 ảnh/chuỗi"; nhưng D1 mất 20% chuỗi | Ẩn tới khi có re-ID, hoặc tính bằng Top-N với N = số chuỗi (E9) — **chờ người dùng** |
| Q10 | Mức mặc định | Mạnh (2) | Cân bằng giảm/an toàn trên D1 | Gọn — **chờ người dùng** |
| Q11 | `person_ids` | Bắt buộc từ MVP | Không có thì ca B mất trắng ở N = 100 | — |
| Q12 | Độ giống cho FL | `max(p_sub, 0,5·p_seq)`, λ_fl 0,1 | CLS gom theo địa điểm | Bỏ FL nếu kiểm định không thấy lợi |
| Q13 | Pha | Một module `phase.py` | Một định nghĩa cho hiệu chỉnh, phủ, giải thích | 12 láng giềng CLS cho hiệu chỉnh nếu kiểm định tốt hơn |
| Q14 | Ảnh chọn tay tầng 1 | Lọc mạnh không tự bỏ; Top-N +0,1, không ép; hộp kiểm biến thành ghim | Ép cứng làm N nhỏ thiếu chỗ | +0,2 nếu người dùng thấy bị bỏ nhiều |
| Q15 | Đầu vào Top-N | Toàn bộ đầu ra tầng 1 | Cho phép N > \|K\|; kết quả tương đương | Hộp kiểm "chỉ trong ảnh đã lọc mạnh" |
| Q16 | Ngưỡng nhất quán | 90% / 80% / báo cáo + cổng an toàn | Đo được 93/86/75; phần chênh ở mức 3 là có chủ đích | — |
| Q17 | Số album khoá | 4 (MVP), tối thiểu 2 | Ba phần dùng chung; thể loại khác nhau nhiều | 1–2 nếu người dùng không đủ album (ghi rõ hạn chế) |
| Q18 | Tên category học | `s2_pair`, `s2_pick`, `s2_global`, `s2_set`; `s2_global` chỉ cùng chuỗi | Thay ảnh giữa hai chuỗi khác nhau là chuyện phủ, không phải đẹp | — |
| Q19 | Nhánh chấm | 4: người / nhóm / thân / cảnh | Ảnh sau lưng/quay đi không phải phong cảnh | — |
| Q20 | Thứ tự hiện khi gắn L2/L3 | Mặc định theo độ giống, không theo giờ | Tôn trọng mức nhạy cảm của người dùng với giờ chụp | Theo giờ nếu người dùng cho phép — **chờ người dùng** |

---

## 15. Câu hỏi mở cần người dùng quyết

1. **Mức mặc định** của Lọc mạnh: "Mạnh" (đề xuất) hay "Gọn"?
2. **Mức "Rất mạnh"** (1 ảnh/chuỗi): hiện ngay kèm cảnh báo (đề xuất), ẩn tới khi có re-ID, hay thay bằng "Top-N với N = số chuỗi"?
3. Khi **gắn nhãn** chuỗi/người (L2/L3), người gắn có được xem ảnh xếp theo giờ chụp không? Máy vẫn tuyệt đối không dùng.
4. Người dùng có thể cung cấp **bao nhiêu album** và album nào làm **tập khoá** (khác thể loại: cưới, sân khấu, thể thao, điện thoại)? Có tự gắn nhãn L1–L4 (~1–1,5 giờ/album) không?
5. Đồng ý đưa **nhãn nháp của D1** (chỉ tên file + cấu trúc nhóm, không mô tả ảnh) vào `data/` của repo không?
6. Nút "Bỏ luôn ảnh lỗi" mặc định tắt: đồng ý?

---

## 16. Giấy phép (thành phần đã có và ứng viên)

| Thành phần | Giấy phép | Trạng thái |
|---|---|---|
| DINOv2-small | Apache-2.0 | đang dùng (tầng 1) |
| YuNet, SFace (OpenCV Zoo) | theo model card OpenCV Zoo (YuNet MIT, SFace Apache-2.0 — kiểm lại ở nguồn) | đang dùng |
| MediaPipe Face Landmarker, Pose Landmarker | Apache-2.0 | đang dùng |
| scikit-learn, scipy, numpy, Pillow, Flask | BSD / HPND / BSD | đang dùng |
| OSNet / torchreid (re-ID, giai đoạn 2) | MIT | ứng viên |
| MediaPipe Hand Landmarker (giai đoạn 2) | Apache-2.0 | ứng viên |
| HSEmotion enet_b0 ONNX (giai đoạn 2) | Apache-2.0 | ứng viên |
| pyiqa: TOPIQ, MUSIQ, LIQE, CLIP-IQA (giai đoạn 2) | NTU S-Lab License + CC BY-NC-SA 4.0 (phi thương mại, xem `docs/RESEARCH.md`); trọng số theo từng mô hình | ứng viên; người dùng chấp nhận, ghi rõ |
| CLIP ViT-B/32 + đầu dò LAION | MIT / Apache-2.0 | ứng viên |
| Dataset chỉ để hiệu chỉnh cột: AVA, AADB, PARA, CUFED, Photo Triage, Market-1501/MSMT17 | nghiên cứu/phi thương mại | không đưa vào repo |
Người phụ trách cập nhật bảng này phải kiểm lại giấy phép ở nguồn gốc khi thêm thành phần.
