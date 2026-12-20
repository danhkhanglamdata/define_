"""Cấu hình chung cho test.

Giới hạn BLAS 1 luồng TRƯỚC khi numpy được nạp: engine tầng 2 gọi rất nhiều phép nhân ma trận nhỏ
(items.t_best, 256x64); khi máy bận, OpenBLAS đa luồng làm mỗi phép chậm hàng trăm lần.
Chỉ đặt khi người chạy chưa tự đặt.
"""
import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
