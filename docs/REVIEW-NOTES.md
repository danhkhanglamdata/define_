# Lỗi tìm thấy trong bản thử (chưa sửa — chờ chốt yêu cầu)

## Sonnet (rà code)
1. `__main__.py` thiếu `if __name__ == "__main__"` -> crash trên Windows/macOS (multiprocessing spawn).
2. RAW+HEIF/TIFF cùng tên: RAW bị xử lý 2 lần, có thể tách RAW và ảnh đi kèm sang 2 thư mục khác nhau.
3. Chế độ `xmp` ghi đè file .xmp có sẵn (mất chỉnh sửa Lightroom).
4. `apply` không kiểm tra trùng tên; lỗi giữa chừng không có log; chạy lại để sót bản cũ.
5. Cache: không tính `--no-faces`/kích thước; lưu cả lỗi; chỉ ghi khi xong toàn bộ.
6. Chạy lại `analyze` xoá các lựa chọn đã duyệt.
7. `/api/choose` không khoá khi ghi `session.json`; không kiểm tra id nhóm.
8. `/img`: ghi thumbnail không nguyên tử; tham số kích thước lỗi -> 500.
9. Kiểm tra "giống đề xuất" sai (so list thay vì set).
10. `learn`: prior bị nhân 1.2 lần; kết nối sqlite không đóng; đường dẫn model có dấu tiếng Việt trên Windows; tải model đồng thời; glob không escape.

## Haiku (unit test, 10/10 pass)
- Ảnh không có mặt được tính "mắt mở" -> có thể thắng ảnh chân dung.
- Ngưỡng nhắm mắt không thống nhất (0.4 vs 0.5).
- Regularization chia cho n -> gần như mất tác dụng khi nhiều dữ liệu.
- sqlite connection không đóng; dòng code thừa `learn.py:67`.
