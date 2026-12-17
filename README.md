# Photo Culler

Lọc một thư mục ảnh chụp liên tiếp: gom ảnh trùng và ảnh gần giống, chọn một ảnh tốt nhất cho mỗi cảnh, và đưa các ca khó cho bạn quyết định. Ảnh gốc không bị sửa, xoá hay di chuyển. Ảnh được chọn được chép sang thư mục đầu ra.

Mọi xử lý chạy trên máy của bạn (chỉ CPU) hoặc trên Google Colab. Ảnh không được gửi ra ngoài.

## Chức năng

Ứng dụng xử lý 5 trường hợp:

| Trường hợp | Xử lý |
|---|---|
| Trùng gần như y hệt (cùng ảnh lưu 2 lần, bản resize, bản nén lại) | Tự giữ bản có độ phân giải lớn nhất |
| Ảnh tương tự, không có người | Chấm theo độ nét, phơi sáng, nhiễu, độ nghiêng chân trời rồi chọn 1 ảnh |
| Ảnh tương tự, có người | Chấm lỗi từng người (nhắm mắt, quay mặt đi, mặt mờ, thiếu mặt) và chọn ảnh ít lỗi nhất |
| Cùng bối cảnh nhưng khác nội dung (đổi tư thế, thêm hoặc bớt người) | Không gộp, giữ cả hai |
| Ảnh đơn có lỗi (mờ, nhắm mắt) | Hỏi bạn giữ hay bỏ |

Có 3 chế độ, chọn trên giao diện:

- **Tự động:** không bao giờ hỏi. Máy tự chọn ở mọi ca.
- **Cân bằng** (mặc định): chỉ hỏi ở ca khó có người và ảnh đơn bị lỗi.
- **Cẩn thận:** hỏi ở mọi nhóm có người, và ở nhóm không người khi điểm các ảnh quá sát nhau.

## Cài đặt

Cần Python 3.10 đến 3.12.

**Windows (PowerShell):**

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Nếu chỉ dùng CPU và muốn bản torch nhẹ hơn, cài torch trước bằng `pip install torch --index-url https://download.pytorch.org/whl/cpu`, rồi chạy `pip install -r requirements.txt`.

Lần chạy đầu cần Internet để tải các mô hình (tự động, 1 lần): DINOv2 (`facebook/dinov2-small`, Hugging Face), MediaPipe Face/Pose Landmarker, OpenCV YuNet (dò mặt) và SFace (nhận dạng người, ~37MB) vào thư mục `models/`.

## Chạy

Mở giao diện web:

```bash
python -m culler web
```

Sau đó mở trình duyệt tại <http://127.0.0.1:8765>. Dán đường dẫn thư mục ảnh, chọn chế độ, rồi bấm bắt đầu phân tích. Khi xong, duyệt các nhóm được đánh dấu và bấm **Xuất kết quả**.

Các tuỳ chọn khác:

```bash
python -m culler web --port 8766 --no-browser
python -m culler run "D:\Anh\ChuyenDiDaLat" --mode balanced --out "D:\Anh\DaLoc"   # không giao diện
python -m culler export "D:\Anh\ChuyenDiDaLat" --out "D:\Anh\DaLoc"                # xuất kết quả đã phân tích
python -m culler train                                                             # học lại trọng số
```

Thư mục đầu ra mặc định là `<thư mục ảnh>_da_loc`, nằm cạnh thư mục ảnh. Đầu ra không được trùng hoặc chứa thư mục ảnh gốc. Thư mục `.culler` được tạo trong thư mục ảnh để lưu bộ nhớ đệm và phiên làm việc.

## Chạy trên Google Colab

Mở `notebooks/colab.ipynb` trong Colab. Sổ tay hướng dẫn mount Google Drive, lấy mã nguồn, cài thư viện, khai báo thư mục, lưu trí nhớ lên Drive và mở giao diện web qua đường link của Colab. Ảnh đọc trực tiếp từ Drive.

## Trí nhớ và cách học

Lựa chọn của bạn được lưu trong `~/.photo-culler` (trên Windows là `%USERPROFILE%\.photo-culler`), gồm `preferences.sqlite` và `weights.json`. Mỗi lần bạn chọn một ảnh trong nhóm có người, máy ghi lại cặp "ảnh được chọn, ảnh bị bỏ". Sau mỗi 10 lựa chọn, máy học lại trọng số cho từng loại (có người, không người) bằng mô hình so sánh cặp. Trọng số học được luôn gần tiêu chuẩn chung, nên ít dữ liệu thì máy gần với mặc định, còn nhiều dữ liệu thì dần theo gu của bạn. Muốn xoá trí nhớ, xoá thư mục `~/.photo-culler`.

## Giới hạn

- Chỉ hỗ trợ ảnh JPEG và PNG. Chưa hỗ trợ RAW, HEIC, panorama, bracketing.
- Các ngưỡng phát hiện và chấm điểm vẫn đang được hiệu chỉnh trên dữ liệu thật. Kết quả có thể chưa khớp với lựa chọn của bạn ở giai đoạn này.
- Chưa có chế độ "lấy N ảnh đẹp nhất" (dự kiến giai đoạn 2).

## Tài liệu

- [docs/SPEC.md](docs/SPEC.md): yêu cầu sản phẩm, các trường hợp xử lý và tiêu chí chấm.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): kiến trúc, API của engine và quy tắc chung.
- [docs/RESEARCH.md](docs/RESEARCH.md): các công trình và sản phẩm tham khảo, kèm giấy phép thư viện.
