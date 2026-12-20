# Hướng dẫn gắn nhãn đánh giá (tầng 2)

Nhãn của bạn là "đáp án" để đo xem máy lọc và chọn ảnh tốt đến đâu. Gắn một lần cho mỗi album, khoảng **1–1,5 giờ cho ~250 ảnh**. Có thể dừng giữa chừng: mọi thao tác được **lưu tự động**.

## Mở trang
1. Chạy tầng 1 trên album như thường lệ (trang chủ → Bắt đầu).
2. Mở `http://127.0.0.1:8765/label?folder=<thư mục album>` (hoặc mở `/label` rồi dán đường dẫn thư mục).
3. Gõ tên người gắn (mặc định `user`). Trang **không** hiện điểm hay nhóm của máy.

## Bốn bước (+ một bước tuỳ chọn)
| Bước | Việc | Phím | Thời gian |
|---|---|---|---|
| 1 · Chấm sao | Từng ảnh (xáo ngẫu nhiên): ★★★ phải có khi giao khách, ★★ nên có, ★ được, ✕ loại | `3` `2` `1` `0`/`X`, tự sang ảnh sau; `←` `→`; `Space` tới ảnh chưa chấm | 12–15 phút |
| 2 · Chuỗi & nhóm nhỏ | **Chuỗi** = cùng người chính, một hoạt động liên tục (hậu cảnh có thể đổi). **Nhóm nhỏ** = trong chuỗi, cùng chỗ, cùng khoảng cách, cùng hướng ảnh, cùng động tác: "chỉ cần 1 ảnh". Mỗi chuỗi có mức quan trọng 1–3 | Bấm chọn ảnh, `Shift`+bấm chọn dải, bấm đúp chọn cả nhóm nhỏ. `N` chuỗi mới · `G` nhóm nhỏ mới trong chuỗi đang chọn · `A` thêm vào nhóm nhỏ đang chọn · `Del` bỏ gán · `1` `2` `3` mức quan trọng · `Esc` bỏ chọn | 20–30 phút |
| 3 · Người chính | Mã người chính A, B, C… (không ghi tên) cho chủ thể của mỗi ảnh; đánh dấu "xa" khi người chính rất nhỏ trong khung | Chọn ảnh rồi gõ chữ cái (gõ lại để bỏ) · `-` đánh dấu xa · `Del` xoá mã | ~15 phút |
| 4 · Ảnh tốt nhất | Mỗi nhóm nhỏ ≥ 2 ảnh (ảnh xáo): chọn 1 ảnh tốt nhất và tick lý do | `1`…`9` chọn ảnh · `Q` mắt · `W` mờ · `E` che mặt · `R` người lạ · `T` biểu cảm · `Y` cắt khung · `U` khác · `Enter` nhóm sau | ~10 phút |
| 5 · Bộ 100 ảnh (tuỳ chọn) | Tự chọn 100 ảnh bạn sẽ giao | Bấm để chọn/bỏ | ~20 phút |

**Mẹo.** Ở bước 2–3, ảnh mặc định xếp **theo độ giống nội dung** nên ảnh cùng chuỗi thường nằm cạnh nhau; có thể chuyển sang **theo giờ chụp** (chỉ để bạn dễ nhìn, máy không bao giờ đọc giờ). Tick "Ẩn ảnh đã gắn" để chỉ thấy ảnh còn lại. Cuối bước 2, nút "Mỗi ảnh còn lẻ thành một chuỗi riêng" gom nhanh các ảnh đứng một mình.

## Quy tắc tập khoá (quan trọng)
- Chọn vai trò album (**phát triển / kiểm định / khoá**) **trước** khi chạy tầng 2 trên album đó: `python tools/stage2_lockbox.py register <thư mục> --code K1 --genre cưới --role lock`.
- Album khoá: gắn nhãn đầy đủ bước 1–4 **trước khi xem bất kỳ kết quả tầng 2 nào** (không mở trang "Lọc thêm"/"Chọn N" trên album đó). Chỉ dùng nhãn của chính bạn.
- Album khoá chỉ chạy đánh giá **một lần** ở mốc phát hành: `python tools/stage2_lockbox.py run <thư mục> --release`. Đã xem chi tiết để sửa lỗi thì album thành album phát triển (`open K1`) và cần album khoá mới. D1 không bao giờ là album khoá.

## Nơi lưu
- Nhãn: `~/.photo-culler/eval/<hash album>.json` — chỉ có tên file và cấu trúc nhóm, không có ảnh hay mô tả ảnh. Hash tính từ nội dung ảnh, đổi tên file không đổi hash.
- Sổ album: `~/.photo-culler/eval/registry.json`; nhật ký chạy khoá: `~/.photo-culler/eval/lockbox_log.json`.
- Không có gì được gửi ra ngoài máy. Không chép các file này vào repo.
