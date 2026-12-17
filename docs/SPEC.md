# Photo Culler — Tài liệu yêu cầu (v1, ĐÃ DUYỆT 2026-12-16)

## 1. Bài toán
Đầu vào: một thư mục (máy tính hoặc Google Drive) chứa rất nhiều ảnh **JPEG/PNG**, trong đó có nhiều ảnh tương tự nhau.
Đầu ra: **một thư mục ảnh đã lọc**. Mỗi "cảnh" chỉ giữ **1 ảnh** tốt nhất. Ảnh gốc không bị xoá hay di chuyển. Ảnh bị loại đơn giản là không được chép sang.

Ngoài phạm vi: RAW/HEIC, panorama, bracketing, chấm thẩm mỹ bằng dịch vụ AI trên mạng.

## 2. Môi trường chạy
- Mọi thứ chạy **tự host**: trên máy tính (chỉ CPU) hoặc **Google Colab**. Không gửi ảnh ra ngoài.
- Trên Colab, Drive được mount trực tiếp (`/content/drive/MyDrive/...`). Giao diện web mở qua đường link Colab cung cấp.
- Tốc độ yêu cầu: **≥ 200 ảnh/phút trên CPU** (≤ 0,3 giây/ảnh).
- Giao diện: **web app**, tiếng Việt.

## 3. Các use case (xử lý tách riêng)

| # | Use case | Ví dụ | Xử lý |
|---|----------|-------|-------|
| UC1 | **Trùng gần như y hệt** | cùng ảnh lưu 2 lần, bản resize, bản nén lại | Tự động giữ bản chất lượng cao nhất (độ phân giải lớn nhất). Không bao giờ hỏi. |
| UC2 | **Ảnh tương tự, không có người** | chụp liên tiếp phong cảnh, đồ vật | Tự chấm theo tiêu chí kỹ thuật (mục 4.1) rồi chọn 1. Chỉ hỏi khi 2 ảnh tốt nhất gần bằng điểm (tuỳ chế độ). |
| UC3 | **Ảnh tương tự, có người** | chụp liên tiếp chân dung hoặc ảnh nhóm | Chấm lỗi từng người (mục 4.2) và chọn ảnh **ít người bị lỗi nhất**. Ca khó thì đưa user chọn. |
| UC4 | **Cùng bối cảnh nhưng khác nội dung** | giơ tay / hạ tay, đổi tư thế, thêm hoặc bớt người | **Không gộp**: coi là 2 cảnh riêng và giữ cả hai. |
| UC5 | **Ảnh đơn lẻ có lỗi** | ảnh duy nhất nhưng mờ hoặc có người nhắm mắt | Không tự loại. **Hỏi user** giữ hay bỏ. |

### Đo mức độ giống nhau (tách UC1 / UC2-3 / UC4)
Mỗi cặp ảnh có **điểm giống nhau 0–100%**, tính từ 3 tầng:
1. **Hash ảnh** (pHash/dHash): bắt UC1 rất nhanh.
2. **Embedding ngữ nghĩa** (DINOv2, Apache-2.0, chạy được trên CPU): cùng bối cảnh hay không.
3. **So sánh nội dung chi tiết** (bước này phân biệt UC4):
   - so khung xương người (MediaPipe Pose): vị trí tay, chân, đầu;
   - số người và vị trí từng người;
   - bản đồ khác biệt theo vùng sau khi căn chỉnh hai ảnh (SSIM).

Ngưỡng: ≥ 97% → UC1. 85–97% và nội dung khớp → cùng nhóm (UC2/UC3). Thấp hơn, hoặc tư thế/số người khác nhau → khác cảnh (UC4).
**Nguyên tắc an toàn:** khi phân vân thì **tách nhóm**. Giữ thừa 1 ảnh tốt hơn là mất 1 ảnh khác cảnh.

## 4. Tiêu chí "ảnh tốt nhất"

### 4.1 Tiêu chuẩn chung (mọi ảnh)
- **Độ nét tại chủ thể**: tại vùng mặt nếu có người, ngược lại tại vùng nổi bật nhất. Không tính trung bình cả ảnh, vì ảnh xoá phông sẽ bị chấm sai.
- **Rung/nhoè chuyển động.**
- **Phơi sáng**: cháy sáng, mất chi tiết vùng tối, quá tối hoặc quá sáng.
- **Nhiễu** (noise).
- **Đường chân trời nghiêng** (ảnh phong cảnh).
- **Bố cục / thẩm mỹ cơ bản**: chủ thể không bị cắt cụt ở mép ảnh.
- Tuỳ chọn, nếu đủ tốc độ: điểm thẩm mỹ chung bằng mô hình tự host. Chỉ dùng khi chạy GPU trên Colab.

Mỗi thể loại (phong cảnh, đồ vật, ảnh người…) dùng một bộ trọng số riêng. Máy tự nhận thể loại.

### 4.2 Ảnh có người: các "lỗi" chấm theo từng người
| Lỗi | Cách đo |
|-----|---------|
| Nhắm / chớp mắt | eyeBlink (MediaPipe Face Landmarker) |
| Miệng méo / đang nói / há miệng | jawOpen, mouth* blendshape |
| Mặt bị mờ | độ nét vùng mặt |
| Quay đi / mất mặt (người có mặt ở ảnh khác trong nhóm nhưng ở ảnh này không thấy mặt) | đếm và khớp mặt giữa các ảnh |
| Bị che mặt | tỷ lệ điểm mốc khuôn mặt bị khuất |
| Không nhìn máy | hướng đầu và mắt (chỉ dùng làm điểm phụ) |
| Cười | điểm cộng, không phải lỗi bắt buộc |

**Cách chọn:** ảnh có **ít lỗi nhất** tính trên tất cả mọi người. Nếu số lỗi bằng nhau thì xét tổng điểm.

**Ca khó → đưa user chọn khi:**
- 2 ảnh tốt nhất có số lỗi bằng nhau và điểm chênh nhau ít;
- biểu cảm (mắt, miệng) giữa các ảnh thay đổi mạnh;
- ảnh tốt nhất vẫn còn người bị lỗi.

## 5. Ba chế độ
| Chế độ | Hỏi user khi nào |
|--------|------------------|
| **Tự động** | Không bao giờ hỏi. Ca khó thì máy tự chọn theo điểm. |
| **Cân bằng** (mặc định) | Ca khó có người (UC3) và ảnh đơn bị lỗi (UC5). |
| **Cẩn thận** | Mọi nhóm có người, và nhóm không người khi điểm sát nhau. |

UC5 (ảnh đơn có lỗi) luôn hỏi, trừ ở chế độ Tự động. Ở chế độ đó ảnh vẫn được giữ.

## 6. Màn hình chọn ảnh
- Hiện **các ảnh phân vân** của một nhóm. Máy đánh dấu ảnh nó đề xuất. User bấm chọn 1 ảnh (phím tắt 1–9, Enter để xác nhận).
- Hiện lý do máy phân vân, ví dụ "2 ảnh cùng 1 người nhắm mắt".
- Không cần chế độ so sánh hay phóng to riêng (câu 15).
- Kết thúc: nút **Xuất kết quả** để chép ảnh đã chọn ra thư mục đầu ra.

## 7. Học theo lựa chọn của user
- **Tiêu chuẩn chung** cố định, cộng với **trọng số riêng cho từng thể loại**.
- Với ảnh có người: mỗi lần user chọn, máy lưu lại cặp (ảnh được chọn, ảnh bị bỏ) và học lại trọng số (pairwise ranking / Bradley-Terry). Trọng số học được bị giới hạn không lệch quá xa tiêu chuẩn chung.
- Bộ nhớ lựa chọn lưu trên máy hoặc trên Drive, nên vẫn còn khi chạy Colab lần sau.

## 8. Kiểm chứng với dữ liệu thật
Sau khi build xong:
1. User đưa bộ ảnh đã có, gồm ảnh gốc và ảnh user đã chọn.
2. Máy chạy rồi xuất báo cáo:
   - % nhóm mà máy chọn trùng với user;
   - các nhóm gộp sai và tách sai;
   - thời gian xử lý mỗi ảnh.
3. Với các ca có người, user chọn trên web. Máy học, rồi so sánh độ chính xác trước và sau khi học.
4. Phân tích các ca sai rồi chỉnh ngưỡng và tiêu chí (Opus phân tích, Sonnet/Haiku sửa và test).

**Tiêu chí đạt:** đạt tốc độ ≥ 200 ảnh/phút. Tỉ lệ máy chọn trùng user sẽ được đặt mục tiêu sau lần đo đầu tiên.

## 9. Phân công đội
- **Opus**: kiến trúc, thuật toán đo giống nhau và chấm điểm, phân tích kết quả thật.
- **Sonnet**: web app, pipeline, xuất kết quả, code review.
- **Haiku**: unit test, bộ dữ liệu thử, notebook Colab, hướng dẫn sử dụng.

## 10. Đã xác nhận
- (a) Quay đi / không thấy mặt = lỗi.
- (b) Mặc định: Cân bằng.
- (c) Chế độ Tự động: ảnh đơn bị lỗi vẫn GIỮ.

## 11. Giai đoạn 2 (đã thống nhất, chưa làm)
- **Chế độ "Lấy N ảnh đẹp nhất"** (ví dụ 100 ảnh trong 1000): lọc trùng trước, sau đó chấm điểm tuyệt đối cho từng ảnh (kỹ thuật + lỗi người + điểm thẩm mỹ từ mô hình tự host), chọn top N có ràng buộc đa dạng bối cảnh (DINOv2/MMR), và học thêm khi user đổi ảnh ra/vào.
