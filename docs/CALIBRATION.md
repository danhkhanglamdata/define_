# Nhật ký hiệu chỉnh trên ảnh thật

Bộ ảnh: bộ ảnh cưới thật của khách (ẩn danh) (ăn hỏi 406 + ăn cưới 474 = 880 JPEG, Sony, 2026-03-29).
Người duyệt (thay user): Claude Opus + 4 agent Sonnet, chọn theo tiêu chuẩn photographer cưới.
Nhãn vòng 1: `data/labels_psc_round1.json` (97 nhóm, theo tên file).

## Những gì ảnh thật cho thấy (và đã sửa)
| Vấn đề | Nguyên nhân | Sửa |
|---|---|---|
| 810/880 ảnh "không có mặt" | MediaPipe Face Landmarker chỉ bắt mặt lớn | YuNet dò mặt (cả mặt nhỏ trong ảnh nhóm) → cắt mặt ở 2048px → Landmarker đọc mắt/miệng |
| 188 cặp ảnh burst bị coi là "trùng y hệt" (UC1) → chọn theo dung lượng file | hash gần giống | UC1 chỉ khi cùng thời điểm chụp (< 0.05s) |
| Tách nhầm vì "số người khác nhau" | khung xương đếm thiếu người trong ảnh nhóm | đếm theo mặt; ảnh đông người cho lệch ~15% |
| Tách nhầm vì "nội dung vùng khác" | người cử động nhẹ | ngưỡng 0.40 khi có người |
| "Nhắm mắt" / "quay mặt đi" báo sai hàng loạt | cô dâu cúi mặt trong nghi lễ, ảnh góc nghiêng chủ ý | **lỗi tính TƯƠNG ĐỐI trên cùng 1 người trong loạt ảnh** |
| "Mặt bị mờ" báo sai | so mặt hàng sau với hàng trước | so với chính người đó, chỉ mặt đủ lớn, ngưỡng cao |
| Nhóm 31 ảnh gộp 3 kiểu chụp | cùng phông nền | đổi khung ngang/dọc = tách; cách nhau > 10s = tách |
| Hỏi user 187 nhóm | "biểu cảm" so giữa người khác nhau | chỉ hỏi khi CÙNG người đổi biểu cảm rõ giữa các tấm không lỗi |

## Kết quả (nhãn tự tin cao/trung bình)
| Chỉ số | Bản đầu | Sau hiệu chỉnh |
|---|---|---|
| Ảnh máy chọn "chấp nhận được" | 74.1% | 82.5% (*) |
| Cặp cảnh khác nhau bị gộp chung | 24/24 nhóm bị lẫn | 7/24 |
| Cảnh giống nhau bị tách | - | 7.4% |
| Nhóm cần user duyệt (Cân bằng) | 187/438 | 45/335 (13%) |
| Tốc độ (4 luồng CPU) | ~600 ảnh/phút | ~475 ảnh/phút |

(*) đo trên chính bộ nhãn dùng để hiệu chỉnh → con số lạc quan. Xem kết quả kiểm tra độc lập bên dưới.

Kiểm tra chéo khi học từ lựa chọn (học trên 1 nửa, đo trên nửa chưa thấy): 74.6% → ~82.6% (trung bình 3 lần chia).
Trọng số học được đã đặt làm tiêu chuẩn khởi đầu (`scoring.DEFAULT_WEIGHTS["people"]`):
mắt tương đối (2.92) và nụ cười tương đối (1.86) quan trọng nhất; số lỗi (-1.47); phơi sáng (1.5).

## Kiểm tra độc lập (bộ nhãn mới, máy chưa từng học) — con số trung thực
`data/labels_psc_test.json`: 40 nhóm mới, không trùng ảnh với vòng 1.
| Chỉ số | Kết quả |
|---|---|
| Ảnh máy chọn "chấp nhận được" | **73.7%** (75.8% với nhãn tự tin) |
| Cùng bộ đó, trọng số TRƯỚC khi học | 65.8% → học từ lựa chọn giúp +8 điểm |
| Nhóm bị lẫn 2 cảnh | 2/40 (5%) |

Thử học lại trên cả 137 nhóm: độ khớp cặp trên tập học giảm (0.61 → 0.57) → KHÔNG thay
tiêu chuẩn khởi đầu (giữ trọng số vòng 1 đã được kiểm chứng độc lập).

## Thử nghiệm KHÔNG áp dụng
- Siết ngưỡng tư thế 1.0 → 0.45: sửa thêm 2 ca gộp nhầm nhưng tách nhầm tăng 7 → 20 nhóm (khung xương còn nhiễu).

## Còn yếu
- Bố cục (người bị cắt ở mép, người đi vào khung) chưa được chấm.
- Phân biệt "đứng thẳng" vs "giơ ngón cái/chắp tay" khi chụp liên tiếp: khung xương chưa đủ tin cậy.
- Mạng phát hiện mắt nhắm trên mặt nhỏ (< 80px) còn sai nhiều.

## Vòng 3 (2026-12-16): ca bắt buộc của người dùng + bộ dữ liệu công khai

### Ca bắt buộc (bộ ảnh điện thoại, 551 ảnh) — `data/labels_phone_required.json`
| Ca | Trước | Sau |
|---|---|---|
| 20261213_053330 / 053334 / 053340 (2 người chỉnh đồng hồ, máy xê dịch) | 053330 bị tách riêng (giống 0.83 < 0.85) | **chung 1 nhóm, giữ 1 tấm** (Cân bằng: hỏi vì biểu cảm khác nhau rõ; máy gợi ý 053330) |
| 20261213_052953 / 052954 | chung nhóm, giữ 1 | giữ nguyên ✔ |

Thay đổi:
- **Ngưỡng giống nhau theo thời gian**: cách ≤2s → 0.75, ≤6s → 0.78, ≤10s → 0.85; 10–60s chỉ ghép khi ≥0.95
  (chụp lại cùng bố cục sau khi chờ khách).
- **Gom nhóm 2 lượt**: lượt 1 tạo nhóm lõi với ngưỡng chuẩn, lượt 2 mới ghép với ngưỡng nới.
  Lý do: gom 1 lượt với ngưỡng nới làm tấm "lưng chừng" chiếm nhóm trước rồi chặn các tấm thật sự giống nhau
  (tách nhầm 9 → 12). Lưu ý `compare()` không đối xứng (căn ảnh sau theo ảnh trước) → giữ đúng thứ tự.
- **Nhận dạng người (OpenCV SFace)**: người chính ở cùng chỗ bị thay bằng người khác (khách lần lượt chụp với
  cô dâu) → khác cảnh. Chỉ xét mặt nhìn thẳng (|yaw| ≤ 20°), rõ (det ≥ 0.9), ≥ 60px, ≥ 50% mặt lớn nhất; ngưỡng 0.30.
- **Khung xương theo từng người**: model tư thế trên cả ảnh chỉ bắt 0–2/8 người trong ảnh nhóm → chạy lại trên
  vùng thân dưới mỗi mặt (`from_face`). Bây giờ bắt 6–7/8. Thân tìm theo mặt KHÔNG dùng để đếm người /
  dò người lạ / "bị che" (vì đương nhiên đổi theo số mặt). Ghép người giữa 2 tấm cho lệch tới 1 thân (người bước đi).

| Chỉ số (PSC) | Đầu vòng | Cuối vòng |
|---|---|---|
| Vòng 1: cặp cảnh khác bị gộp | 8/27 | 8/27 |
| Vòng 1: cảnh giống bị tách | 9/118 | **8/118 (6.8%)** |
| Test: gộp / tách | 4/4, 0/43 | 4/4, 1/43 |
| Chọn ảnh chấp nhận được (vòng 1 / test) | 79.0% / 78.9% | 79.0% / 78.9% |
| Tốc độ (4 luồng) | ~415–475 ảnh/phút | **~330–350 ảnh/phút** (vẫn > 200) |
| Nhóm cần duyệt (Cân bằng) | PSC ~45, phone 30 | PSC 56, phone 34 |

### Mắt nhắm — kiểm trên bộ công khai CEW (2423 mặt, 1192 nhắm / 1231 mở)
- Chỉ số `eyes_open` phân biệt rất tốt: **AUC 0.992**. Nhưng ngưỡng tuyệt đối cũ 0.12 bắt được **0%** mắt nhắm
  (mắt nhắm trên CEW có điểm trung vị 0.32).
- Xem tận mắt mặt thật PSC/phone theo từng khoảng điểm: < 0.30 hầu như đều nhắm; 0.30–0.38 nhắm / nhìn xuống;
  0.38–0.45 lẫn mắt híp khi cười (không phải lỗi).
- → Ảnh đơn (UC5): ngưỡng **0.33** (CEW: bắt 55% mắt nhắm, báo nhầm 0.2%), chỉ xét mặt chính (≥100px, ≥50% mặt
  lớn nhất, det ≥ 0.8, |yaw| ≤ 35°) để không báo nhầm người qua đường / mặt nghiêng / ảnh tối nhiễu.
  Nhãn: "nhắm mắt / nhìn xuống". Ảnh chuỗi vẫn dùng so sánh tương đối theo từng người (không đổi).

### Đã thử, KHÔNG áp dụng
- Quy tắc "cử chỉ đồng loạt" (≥2 người đổi tay > 0.6 thân): bắt thêm 1–2 ca gộp nhầm nhưng tách nhầm ~5 cặp cùng cảnh.
- Nới khoảng cách thời gian 60s mà không có nhận dạng người: gộp nhầm 2 lượt khách khác nhau chụp với cô dâu.

### Bộ dữ liệu công khai
- CEW (mắt nhắm): đã dùng (chỉ để nghiên cứu, không phát hành lại).
- California-ND (ảnh gần trùng, 701 ảnh, 10 người chấm): đã tải nhưng file zip có mật khẩu, tác giả chỉ gửi qua email.
- Photo Triage (Princeton): máy chủ gốc đã ngừng; bản Kaggle cần tài khoản/API key Kaggle.

### Còn yếu
- Đổi tư thế tinh (tạo dáng trái tim, khoác tay ↔ chắp tay) trong ảnh nhóm đông: khung xương từng người còn nhiễu.
- Đứng ↔ quỳ khi người đó cũng bước ngang (cầu hôn) — chưa bắt chắc chắn.
- Ảnh chạy bộ / đường phố: đôi khi tách 1 tấm tạo dáng nhóm do nhiễu khung xương chân.

## Vòng 4 (2026-12-17): Princeton-Adobe Photo Triage (Chang et al., SIGGRAPH 2016)
Bộ dữ liệu người dùng tải từ Kaggle: 4.755 chuỗi ảnh có người chấm (train 4.560 chuỗi / 12.075 cặp,
val 195 chuỗi / 483 cặp), ảnh 800px, không có EXIF. Chỉ dùng để đánh giá/học, không phát hành lại.
Công cụ: `tools/eval_phototriage.py`, `tools/train_aesthetic.py` (cần scikit-learn, chỉ khi học lại).

### Phát hiện
- Bộ chấm điểm cũ (lỗi kỹ thuật: mờ, mắt, phơi sáng) **gần như đoán ngẫu nhiên** trên bộ này:
  54.5% cặp đồng thuận > 70%, top-1 42.6%. Người chấm chọn theo **bố cục / sự hấp dẫn**
  (lý do ghi lại: "khung quá hẹp", "không thú vị", "ít thấy phông nền").
- "Chuỗi" trong Photo Triage rộng hơn "cùng cảnh" của SPEC (đổi ngang/dọc, đổi góc, đổi tư thế;
  25% cặp liền nhau có độ giống < 0.72) → máy tách 65% chuỗi. Đây là ĐÚNG theo SPEC (giơ tay ≠ hạ tay),
  nên không chỉnh gom nhóm theo bộ này.

### Điểm "gu" học từ người chấm
- Mô hình: điểm = w · emb (vector DINOv2 sẵn có → không tốn thêm thời gian), học theo cặp
  (logistic, đối xứng, trọng số theo mức đồng thuận), C = 10. Lưu ở `culler/data/aesthetic_dino.npy`
  (học trên train, val giữ để kiểm tra).
- Riêng điểm "gu": val **69.2%** cặp đồng thuận (bài báo gốc, mạng sâu tinh chỉnh: ~73%).
- Ghép vào bộ chấm (đặc trưng `aesthetic`, cả "people" lẫn "scene"), trọng số thích nghi:
  chuỗi gần như y hệt → trọng số 0.25 (lỗi mắt/mờ quyết định); chuỗi khác bố cục (độ giống trung bình
  < 0.77) → gấp 4 lần (bố cục quyết định).

| Trọng số "gu" | Photo Triage val | PSC vòng 1 | PSC test |
|---|---|---|---|
| 0 (cũ) | 54.3% | 79.0% | 78.9% |
| **0.25 thích nghi (chọn)** | **64.0%** | **80.2%** | **78.9%** |
| 0.5 thích nghi | 66.8% | 81.5% | 76.3% |
| 2.0 cố định | 69.2% | 80.2% | 65.8% |

Chọn mức không làm kém bộ ảnh cưới của người dùng. Lưu ý: val Photo Triage đã dùng để chọn C và trọng số
→ con số hơi lạc quan. Bộ học từ lựa chọn của người dùng (learn.py) sẽ tự chỉnh thêm trọng số này;
trọng số đã học trước đó (khác danh sách đặc trưng) tự bị bỏ, quay về mặc định.

**Chốt với người dùng (2026-12-17): "chấm lỗi là chính, giữ an toàn cho ảnh cưới".**
Thêm quy tắc cứng trong `decide()`: điểm "gu" chỉ được đổi ảnh giữ lại khi ảnh mới không có điểm lỗi
cao hơn ảnh máy chọn nếu bỏ "gu". Kết quả: PSC đổi lựa chọn 9/205 nhóm, phone 9/95 nhóm, **0 nhóm chọn
tấm nhiều lỗi hơn** (trước quy tắc: 2 nhóm). PSC vòng 1 79.0%, test 78.9%; Photo Triage val 64.0%.

**Cập nhật 2026-12-17: TẠM TẮT điểm "gu"** (`scoring.AESTHETIC_ENABLED = False`) theo yêu cầu người dùng —
mục tiêu giai đoạn 1 là lọc ảnh trùng / ảnh giống nhau, chấm lỗi là chính. Mô hình và công cụ học vẫn giữ
(`culler/data/aesthetic_dino.npy`, `tools/train_aesthetic.py`) để dùng cho giai đoạn 2 (chọn N ảnh đẹp nhất).

## Vòng 5 (2026-12-17): thêm 8 bộ dữ liệu công khai
Chỉ dùng nội bộ để đánh giá/hiệu chỉnh, không phát hành lại (giấy phép ghi trong báo cáo tải về; CelebA: chỉ
nghiên cứu phi thương mại). Không tải được: MFND, INRIA Holidays (máy chủ chết), bộ "burst" của Microsoft (chưa công bố).

| Bộ | Dùng để kiểm | Kết quả |
|---|---|---|
| UKBench (600 nhóm × 4 ảnh cùng vật thể, góc khác) | gộp nhầm ảnh KHÁC nhau | chụp cách 5s: chỉ **4/600** nhóm máy lẫn 2 vật thể (cách 60s: 0). Tách 489/600 — đúng chủ ý: đổi góc/xoay vật = ảnh khác theo SPEC |
| SPAQ (3000 ảnh điện thoại, người chấm độ nét/sáng) | ảnh mờ, phơi sáng | độ nét chủ thể vs người chấm: Spearman 0.73; phân biệt mờ/nét **AUC 0.958** |
| KonIQ-10k++ (3883 ảnh, phiếu "mờ") | ảnh mờ | **AUC 0.974** |
| BID (586 ảnh mờ thật) | ảnh mờ | AUC 0.846 (mờ chuyển động phức tạp khó hơn) |
| GENKI-4K (4000 mặt, nhãn cười) | nụ cười | **AUC 0.980** (cười: trung vị 0.84, không cười: 0.00) |
| CelebA (6654 mặt) | cười / há miệng / mặt mờ / mắt híp | 0.969 / 0.797 / 0.73 / 0.886 |
| MRL Eye | — | chỉ có ảnh cắt riêng con mắt, không chạy được bộ đọc khuôn mặt → không dùng |

Thay đổi:
- `SINGLE_BLUR` 4.0 → **4.5**: bắt ảnh lẻ bị mờ 47% → 62% (SPAQ), báo nhầm 0.8% → 1.5%.
  Ảnh của người dùng (PSC, phone) nét nhất định: tấm thấp nhất 5.7 → không thêm câu hỏi nào.
- Phơi sáng: thêm `exposure_abs` (điểm chặt, chỉ để BÁO ẢNH LẺ hỏng): bắt 33% → **55%**, báo nhầm 4.8% → **0.7%**.
  Điểm `exposure` cũ (mềm) vẫn dùng khi SO SÁNH các tấm trong loạt — dùng điểm chặt ở đây làm máy chọn sai
  1 nhóm ảnh cưới chủ ý tối nhẹ (DSC04496/97), nên tách làm 2.
- Ngưỡng biểu cảm `EXPRESSION_SPREAD` 0.45 được xác nhận: nằm đúng khoảng giữa cười (≥0.73) và không cười (≤0.27).
- Kết quả trên ảnh người dùng giữ nguyên: PSC 79.0% / 78.9%, 2 ca bắt buộc đúng, PSC 56 / phone 34 nhóm cần duyệt.
