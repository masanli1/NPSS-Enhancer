"""C 加速：把 common.extremum_position 换成 C 实现（逐字节一致）

瓶颈：extremum_position 占整体 ~67%（168 次调用，逐像素 2×2/4×4 均值）。
C 版单核 6.5×，端到端约 2×。
找不到编译好的库时自动退回纯 Python，功能不受影响。
"""
from __future__ import annotations

import ctypes
import os
import sys

_LIB = None
_ORIG = None
_ENABLED = False
LAST_ERROR = ""


def _candidates():
    here = os.path.dirname(os.path.abspath(__file__))
    roots = [getattr(sys, "_MEIPASS", ""), here, os.getcwd()]
    # PyInstaller onedir：可执行文件在 Contents/MacOS，资源在 ../Frameworks 与 ../Resources
    exe = os.path.dirname(os.path.abspath(sys.executable))
    for sub in ("../Frameworks", "../Resources", "Frameworks", "Resources"):
        roots.append(os.path.normpath(os.path.join(exe, sub)))
    names = ["libextremum.dylib", "libextremum.so", "extremum.dll"]
    for r in roots:
        if not r:
            continue
        for n in names:
            p = os.path.join(r, n)
            if os.path.exists(p):
                yield p


def available() -> bool:
    return any(True for _ in _candidates())


def _load():
    global _LIB, LAST_ERROR
    if _LIB is not None:
        return _LIB
    errs = []
    for p in _candidates():
        try:
            lib = ctypes.CDLL(p)
            lib.extremum_position_c.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                                ctypes.c_int, ctypes.c_int]
            _LIB = lib
            LAST_ERROR = ""
            return lib
        except Exception as e:
            errs.append("%s: %s" % (p, e))
            continue
    LAST_ERROR = " | ".join(errs[:2]) if errs else "找不到 libextremum 库"
    return None


def install() -> bool:
    """装上 C 版；成功返回 True，没有库或已装返回 False"""
    global _ORIG, _ENABLED
    if _ENABLED:
        return False
    lib = _load()
    if lib is None:
        return False
    import numpy as np
    import common as C
    if getattr(C.extremum_position, "_npss_c", False):
        return False

    def c_extremum(mag):
        F, T = mag.shape
        m = np.ascontiguousarray(mag, np.float32)
        out = np.empty((F, T), np.int8)
        lib.extremum_position_c(m.ctypes.data, out.ctypes.data, int(F), int(T))
        return out

    c_extremum._npss_c = True
    _ORIG = C.extremum_position
    C.extremum_position = c_extremum
    _ENABLED = True
    return True


def uninstall() -> None:
    global _ORIG, _ENABLED
    if not _ENABLED:
        return
    import common as C
    if _ORIG is not None:
        C.extremum_position = _ORIG
    _ORIG = None
    _ENABLED = False


def status() -> str:
    if _ENABLED:
        return "已启用"
    if not available():
        return "不可用（未找到库）"
    return "可用未启用" + (("：" + LAST_ERROR) if LAST_ERROR else "")
