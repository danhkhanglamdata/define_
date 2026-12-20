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
| Cùng bối cảnh nhưng khác nội dung (đổi tư thế, thêm hoặc bớt người, đổi vật cầm trên tay) | Không gộp, giữ cả hai |
| Ảnh đơn có lỗi (mờ, nhắm mắt) | Hỏi bạn giữ hay bỏ |

Hai ảnh là "cùng cảnh" khi cùng người chính, cùng chỗ, cùng tư thế và cùng vật đang cầm. Ví dụ, bố mẹ bê lần lượt từng lẵng lễ thì mỗi lẵng là một cảnh riêng. Việc gom nhóm **chỉ dựa vào nội dung ảnh**, không dùng giờ chụp, tên file hay thứ tự file, và xét trên toàn bộ thư mục.

Có 3 chế độ, chọn trên giao diện:

- **Tự động:** không bao giờ hỏi. Máy tự chọn ở mọi ca.
- **Cân bằng** (mặc định): chỉ hỏi ở ca khó có người và ảnh đơn bị lỗi.
- **Cẩn thận:** hỏi ở mọi nhóm có người, và ở nhóm không người khi điểm các ảnh quá sát nhau.

## Cài đặt

Cần Python 3.10 đến 3.13 (đã kiểm tra trên 3.13).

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

Khi cập nhật mã nguồn (`git pull`), chạy lại `pip install -r requirements.txt` để có thư viện mới.

Lần chạy đầu cần Internet để tải các mô hình (tự động, 1 lần): DINOv2 (`facebook/dinov2-small`, Hugging Face), MediaPipe Face/Pose Landmarker, OpenCV YuNet (dò mặt) và SFace (nhận dạng người, ~37MB) vào thư mục `models/`.

### Cấu hình máy

| | Tối thiểu | Khuyến nghị |
|---|---|---|
| CPU | 2 nhân | 4 nhân trở lên (không cần GPU) |
| RAM | 4 GB | 8 GB trở lên |
| Ổ đĩa | ~1,5 GB cho thư viện và mô hình | thêm ~80 KB mỗi ảnh cho bộ nhớ đệm |

- **Tốc độ:** đo trên 4 nhân, phân tích khoảng 270–320 ảnh/phút; ảnh rất lớn (33 MP) khoảng 180–240 ảnh/phút. Gom nhóm 2.000 ảnh mất khoảng 2–3 phút.
- **RAM:** mỗi tiến trình phân tích cần khoảng 1,3 GB. Số tiến trình mặc định là số nhân trừ 1, và tự giảm nếu RAM trống không đủ.
- **Đổi số tiến trình:** dùng `--workers N`, hoặc biến môi trường `CULLER_WORKERS=N`.
- **Ảnh gây lỗi:** nếu một ảnh làm tiến trình phân tích dừng đột ngột, chỉ ảnh đó bị báo lỗi, các ảnh còn lại vẫn chạy tiếp.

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

Thư mục đầu ra mặc định là `<thư mục ảnh>_da_loc`, nằm cạnh thư mục ảnh. Đầu ra không được trùng hoặc chứa thư mục ảnh gốc. Thư mục `.culler` được tạo trong thư mục ảnh để lưu bộ nhớ đệm (`features.json`, thư mục con `geo/`) và phiên làm việc. Lần sau phân tích lại cùng thư mục, máy dùng lại bộ nhớ đệm nên nhanh hơn nhiều. Khi bản mới đổi cách đo đặc trưng ảnh, các ảnh sẽ được phân tích lại 1 lần (tự động). Xoá `.culler` là an toàn: ảnh gốc không bị ảnh hưởng.

## Lọc thêm (tầng 2): "Lọc mạnh hơn" và "Chọn N ảnh đẹp"

Sau tầng 1 vẫn còn nhiều ảnh không trùng nhau nhưng cùng một **chuỗi** hoạt động của cùng người (chạy từ xa lại gần, một bài khởi động…). Tầng 2 lấy đúng các ảnh tầng 1 giữ lại (kể cả lựa chọn tay của bạn) và gom tiếp thành **chuỗi → nhóm nhỏ → ảnh**. Giống tầng 1, việc gom **chỉ dựa vào nội dung ảnh**: không dùng giờ chụp, tên file hay thứ tự file. Ảnh gốc không bị sửa, xoá hay di chuyển.

- **chuỗi:** ảnh của cùng (các) người chính trong một hoạt động liên tục; hậu cảnh, khoảng cách có thể đổi.
- **nhóm nhỏ:** trong chuỗi, cùng chỗ, cùng khoảng cách, cùng hướng ảnh, cùng động tác: chỉ cần 1 ảnh.

**Lọc mạnh hơn** có 3 mức:

| Mức | Giữ |
|---|---|
| Gọn | mỗi nhóm nhỏ 1 ảnh |
| Mạnh (mặc định) | mỗi chuỗi tối đa ⌈√k⌉ ảnh (k = số nhóm nhỏ của chuỗi), kèm sàn chất lượng |
| Rất mạnh | mỗi chuỗi 1 ảnh; **có thể bỏ sót người** (có cảnh báo) |

Khi máy không chắc hai ảnh có cùng người/cùng lúc, máy **giữ cả hai** và đưa cặp đó vào hàng đợi **"Cần bạn xem"**. Ảnh lỗi (chụp nhầm, mờ nặng) được đưa vào khu "Ảnh lỗi"; chỉ bị bỏ khi bạn bật "Bỏ luôn ảnh lỗi" (mặc định tắt). Ảnh bạn đã chọn tay ở tầng 1 không bao giờ tự bị bỏ.

**Chọn N ảnh đẹp** (ví dụ 100, 200 hoặc 30%) trả về N ảnh đẹp nhưng **phủ đủ** chuỗi, người chính và các phần của buổi chụp. "Đẹp" được chấm bằng nhiều tiêu chí (chủ thể to/gần, mặt rõ, mắt mở, cười, cử chỉ, độ nét, phơi sáng, bố cục; trừ điểm khi bị cắt khung, có người lạ chen, mặt bị che), không tiêu chí nào thắng tuyệt đối. Kết quả lồng nhau: Top-100 nằm trong Top-200, nên kéo N chỉ thêm/bớt ở cuối. Bạn có thể ⭐ Ghim, ✕ Không lấy, ⇄ Đổi từng ảnh; mỗi ảnh có lý do bằng tiếng Việt.

Trên web: sau khi tầng 1 xong, trang chủ có khối **"Lọc thêm"**; trang **"Lọc thêm theo chuỗi"** (`/series`) hiện từng chuỗi, nhóm nhỏ, ảnh giữ/bỏ, ảnh thay thế và hàng đợi "Cần bạn xem".

Dòng lệnh:

```bash
python -m culler refine "D:\Anh\SuKien" --level 2            # 1 Gọn, 2 Mạnh, 3 Rất mạnh [--drop-rejects]
python -m culler topn   "D:\Anh\SuKien" --n 100              # hoặc --pct 30 [--balance 1.0]
python -m culler export "D:\Anh\SuKien" --stage filter       # -> D:\Anh\SuKien_loc_manh
python -m culler export "D:\Anh\SuKien" --stage topn         # -> D:\Anh\SuKien_top100
```

Tầng 2 xuất ra **thư mục riêng** (`<thư mục>_loc_manh`, `<thư mục>_top<N>`), không đụng thư mục xuất của tầng 1; nếu bạn trỏ vào thư mục xuất tầng 1, máy từ chối (dòng lệnh cần `--force`, web hỏi lại). `report.csv` có thêm các cột chuỗi, nhóm nhỏ, người, pha, điểm, lỗi, ảnh thay thế, lý do, hạng Top-N.

- **Tốc độ:** lần đầu thêm khoảng 0,1–0,3 giây/ảnh trên CPU 4 nhân (đọc lại ảnh để lấy đặc trưng người, lưu ở `.culler/stage2/`); sau đó đổi mức hay đổi N gần như tức thì.
- **Phân tích lại tầng 1** sau khi đã chạy tầng 2: kết quả tầng 2 được đánh dấu "cũ" và tính lại; ghim/không lấy của bạn được giữ theo nội dung ảnh.
- **Tham số:** `culler/data/stage2_defaults.json`; bản riêng của bạn đặt ở `~/.photo-culler/stage2.json` (chỉ ghi các khoá muốn đổi).
- **Gắn nhãn để đánh giá** (cho người phát triển/người dùng muốn đo): xem [docs/HUONG_DAN_GAN_NHAN.md](docs/HUONG_DAN_GAN_NHAN.md). Nhãn chỉ chứa tên file và lưu ở `~/.photo-culler/eval/`, không vào repo.

### Giấy phép thành phần tầng 2

Tầng 2 không thêm mô hình mới: dùng lại DINOv2-small (Apache-2.0), OpenCV YuNet/SFace (OpenCV Zoo; YuNet MIT, SFace Apache-2.0), MediaPipe Face/Pose Landmarker (Apache-2.0) của tầng 1. Thư viện mới cần khi chạy: SciPy (BSD-3-Clause), scikit-learn (BSD-3-Clause). Các ứng viên ở giai đoạn sau (re-ID, IQA…) và giấy phép của chúng: `docs/STAGE2_SPEC.md` mục 16.

## Chạy trên Google Colab

Mở `notebooks/colab.ipynb` trong Colab. Sổ tay hướng dẫn mount Google Drive, lấy mã nguồn, cài thư viện, khai báo thư mục, lưu trí nhớ lên Drive và mở giao diện web qua đường link của Colab. Ảnh đọc trực tiếp từ Drive.

## Trí nhớ và cách học

Lựa chọn của bạn được lưu trong `~/.photo-culler` (trên Windows là `%USERPROFILE%\.photo-culler`), gồm `preferences.sqlite` và `weights.json`. Mỗi lần bạn chọn một ảnh trong nhóm có người, máy ghi lại cặp "ảnh được chọn, ảnh bị bỏ". Sau mỗi 10 lựa chọn, máy học lại trọng số cho từng loại (có người, không người) bằng mô hình so sánh cặp. Trọng số học được luôn gần tiêu chuẩn chung, nên ít dữ liệu thì máy gần với mặc định, còn nhiều dữ liệu thì dần theo gu của bạn. Muốn xoá trí nhớ, xoá thư mục `~/.photo-culler`.

## Mô hình đi kèm và huấn luyện lại (cho nhà phát triển)

Các mô hình đã huấn luyện nằm sẵn trong `culler/data/`, khi chạy chỉ cần numpy:

- `pair_model.json`: mô hình "2 ảnh có cùng cảnh không" (cây tăng cường, 27 số đo), học từ khoảng 900 cặp ảnh đã duyệt bằng mắt.
- `pick_weights.json`: trọng số chọn ảnh tốt nhất trong nhóm có người (mắt mở, quay mặt, cười, độ nét mặt...).
- `dino_pca64.npz`: phép chiếu thu gọn đặc trưng DINOv2 dùng để so khớp từng mảnh ảnh.

Nhãn huấn luyện nằm trong `data/`, chỉ gồm tên file, không có ảnh. Muốn huấn luyện lại, cần các thư mục ảnh đã được phân tích:

```bash
python tools/train_pairs.py data/labels_pairs_agent.json <thư-mục-ảnh-1> <thư-mục-ảnh-2> --save
python tools/train_pick.py <thư-mục-ảnh-1> <thư-mục-ảnh-2> --save
pytest -q
```

## Giới hạn

- Chỉ hỗ trợ ảnh JPEG và PNG. Chưa hỗ trợ RAW, HEIC, panorama, bracketing.
- Các ngưỡng phát hiện và chấm điểm vẫn đang được hiệu chỉnh trên dữ liệu thật. Kết quả có thể chưa khớp với lựa chọn của bạn ở giai đoạn này.
- Tầng 2 (Lọc thêm, Chọn N ảnh đẹp) đang ở bản thử: tham số mới chỉnh trên một album phát triển, chưa qua tập kiểm khoá (xem bên dưới).

## Tài liệu

- [docs/SPEC.md](docs/SPEC.md): yêu cầu sản phẩm, các trường hợp xử lý và tiêu chí chấm.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): kiến trúc, API của engine và quy tắc chung.
- [docs/STAGE2_SPEC.md](docs/STAGE2_SPEC.md), [docs/STAGE2_PLAN.md](docs/STAGE2_PLAN.md): đặc tả và kế hoạch tầng 2.
- [docs/HUONG_DAN_GAN_NHAN.md](docs/HUONG_DAN_GAN_NHAN.md): hướng dẫn gắn nhãn đánh giá tầng 2.
- [docs/RESEARCH.md](docs/RESEARCH.md): các công trình và sản phẩm tham khảo, kèm giấy phép thư viện.
