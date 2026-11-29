"""并集版音频降噪（新算法，不改动 vendor/NPSS-Enhancer 的源码）

规则：两个门控估计在同一点上如果一致，只取一次（并集）；
      只有不一致的部分才叠加。

原版：G = 0.5 * (Gs + Gg)      ← 平均叠加
本版：G = max(Gs, Gg)          ← 并集

做法：导入原算法后，**只用运行时替换** multi_stat.loads 返回的门控 G，
      原仓库文件一个字节都不改；退出时恢复原函数。
"""
from __future__ import annotations

import time

_lock_patch = None


def _make_patched():
    import numpy as np
    import multi_stat as MS

    orig = MS.loads

    def loads_union(x, sr=MS.SR, voice=False, seed=7, low_floor=None,
                    fast=False, energy=True, view_profile="freq",
                    view_beta=0.5, stoi_guard=False, stoi_alpha=0.25, **kw):
        L = orig(x, sr=sr, voice=voice, seed=seed, low_floor=low_floor,
                 fast=fast, energy=energy, view_profile=view_profile,
                 view_beta=view_beta, stoi_guard=stoi_guard,
                 stoi_alpha=stoi_alpha, **kw)
        # 并集：相同处只取一次
        G = np.maximum(L.Gs, L.Gg).astype(np.float32)
        G = MS._profile_gate(G, L.M, L.S, x, profile=view_profile,
                             beta=view_beta)
        if stoi_guard:
            G = MS._stoi_guard(G, L.M, stoi_alpha)
        return L._replace(G=np.clip(G, 0.0, 1.0).astype(np.float32))

    return orig, loads_union


def install() -> bool:
    """把并集规则装上去；返回是否是新装的"""
    global _lock_patch
    import multi_stat as MS
    if getattr(MS.loads, "_npss_union", False):
        return False
    orig, patched = _make_patched()
    patched._npss_union = True
    patched._npss_orig = orig
    MS.loads = patched
    _lock_patch = (MS, orig)
    return True


def uninstall() -> None:
    global _lock_patch
    if _lock_patch is None:
        return
    MS, orig = _lock_patch
    MS.loads = orig
    _lock_patch = None


def enhance(src: str, dst: str, *, content_mode: str = "music", fast=True,
            workers: int = 2, chunk_sec: float = 20.0, proc_sr: int = 16000,
            passes: int = 3, progress=None) -> float:
    """与 app.npss.enhance 同样的接口，但内部用并集规则"""
    import engine as E
    t0 = time.time()
    install()
    try:
        E.process_file(src, dst, mode="audio", content_mode=content_mode,
                       multi_stat=True, fast=fast, workers=int(workers),
                       chunk_sec=float(chunk_sec), proc_sr=int(proc_sr),
                       passes=int(passes), progress=progress)
    finally:
        uninstall()
    return round(time.time() - t0, 2)
