"""Nhóm luồng "khẩn cấp" làm chuẩn đo cho các phép thử oracle ưu tiên.

Chọn tất định theo crc32(flow.id) ⇒ mọi phương pháp, mọi tiến trình thấy cùng một tập luồng.
Đặt ở `core/` (trung lập) để cả `ga/`, `experiments/` dùng được mà không phụ thuộc lẫn nhau.
Các phương pháp không phải oracle KHÔNG được dùng hàm này để định tuyến / xếp lớp.
"""
from __future__ import annotations

import zlib


def is_critical(flow_id: int, fraction: float) -> bool:
    """True nếu luồng `flow_id` thuộc nhóm khẩn cấp có tỉ lệ `fraction` (≤ 0 → không luồng nào)."""
    if fraction <= 0:
        return False
    return zlib.crc32(f"critical:{int(flow_id)}".encode()) % 100_000 < fraction * 100_000


__all__ = ["is_critical"]
