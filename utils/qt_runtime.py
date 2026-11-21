"""
Qt 运行环境初始化模块。

处理 Windows 系统下 PySide6 的 ICU DLL 兼容问题。
必须在导入 PySide6 或 Matplotlib Qt 后端之前调用。
"""

import os
import sys
import ctypes
from pathlib import Path


_icu_dll = None


def prepare_qt_runtime():
    """初始化 Qt 所需的运行环境。"""

    global _icu_dll

    # 非 Windows 系统不需要此项处理
    if sys.platform != "win32":
        return

    # 避免重复加载
    if _icu_dll is not None:
        return

    # 获取 Windows 系统 ICU 动态链接库
    dll_path = (
        Path(os.environ["SystemRoot"])
        / "System32"
        / "icuuc.dll"
    )

    # 预加载系统自带的 ICU 库
    if dll_path.is_file():
        _icu_dll = ctypes.WinDLL(str(dll_path))