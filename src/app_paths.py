"""
Trình quản lý đường dẫn tương thích 100% giữa chế độ chạy mã nguồn (dev)
và bản đóng gói độc lập PyInstaller (.exe).

- resource_path(*parts): tệp tài nguyên chỉ đọc (assets/models, assets/config, assets/patterns).
- app_path(*parts): thư mục ghi dữ liệu cạnh file .exe (output/, file API key do người dùng tự lưu).
"""

import os
import sys


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def get_bundle_dir() -> str:
    """Thư mục chứa tài nguyên đóng gói (_MEIPASS khi đóng gói .exe, hoặc thư mục gốc dự án khi chạy .py)."""
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        return os.path.abspath(str(sys._MEIPASS))
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def get_app_dir() -> str:
    """Thư mục ghi dữ liệu của ứng dụng (cạnh file .exe khi đóng gói, hoặc thư mục gốc dự án khi chạy .py)."""
    if is_frozen():
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def resource_path(*parts: str) -> str:
    """Trả đường dẫn tuyệt đối tới tài nguyên đóng gói (ưu tiên file đè cạnh .exe nếu có)."""
    if is_frozen():
        override = os.path.abspath(os.path.join(get_app_dir(), *parts))
        if os.path.exists(override):
            return override
    return os.path.abspath(os.path.join(get_bundle_dir(), *parts))


def app_path(*parts: str) -> str:
    """Trả đường dẫn tuyệt đối trong thư mục ghi dữ liệu cạnh .exe (ví dụ output/...)."""
    return os.path.abspath(os.path.join(get_app_dir(), *parts))
