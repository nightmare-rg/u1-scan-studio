"""The PyTorch device for model building: "cuda" (NVIDIA, or AMD with ROCm) or "mps" (Apple Silicon). OK: one of them is usable."""
import os, importlib.util
import torch
HIP = bool(getattr(torch.version, "hip", None))   # AMD ROCm PyTorch: the card shows as a "cuda" device
if HIP and os.name == "nt":
    # 2026-12-25 AMD on Windows (requirements-gpu-amd.txt): Triton finds AMD's SDK through "rocm-sdk path --root", which is
    # not on PATH when the app starts the build; without it Triton cannot build its kernel launcher. ROCM_HOME = the same
    # folder (rocm_sdk_devel). Triton's bundled TinyCC then compiles the launcher: no Visual Studio needed (checked here)
    _sp = importlib.util.find_spec("_rocm_sdk_devel")
    if _sp and _sp.submodule_search_locations: os.environ.setdefault("ROCM_HOME", list(_sp.submodule_search_locations)[0])
_mps = not torch.cuda.is_available() and torch.backends.mps.is_available()
DEV = "mps" if _mps else "cuda"
OK = _mps or torch.cuda.is_available()

def mem_info():
    """(free, total) bytes. Apple Silicon shares the RAM: total is what Metal recommends using."""
    if not _mps: return torch.cuda.mem_get_info()
    total = torch.mps.recommended_max_memory(); return total - torch.mps.driver_allocated_memory(), total

def used(): return torch.mps.driver_allocated_memory() if _mps else torch.cuda.max_memory_allocated()   # MPS keeps no peak
def empty_cache(): (torch.mps if _mps else torch.cuda).empty_cache()
def is_oom(e): return isinstance(e, torch.OutOfMemoryError) or "MPS backend out of memory" in str(e)
def pin(x): return x if _mps else x.pin_memory()   # shared RAM: nothing to pin for

if __name__ == "__main__":   # app/server.py gpu_check reads this line
    import subprocess
    if HIP: print("HIP", torch.version.hip)   # server.py: AMD driver hint when the card is not seen
    print("GPU", "-" if not OK else torch.cuda.get_device_name(0) if not _mps else
          subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or "Apple GPU")
    # 2026-12-27 (GitHub issue #8): a PyTorch built without kernels for the card (CUDA 12.6 build, RTX 5090) still finds
    # it; the build then stopped with "no kernel image is available". A small calculation tells before a build starts
    if OK and not _mps:
        try: assert int((torch.ones(4, device=DEV) * 2).sum()) == 8
        except Exception as e: print("NOKERNEL", torch.cuda.get_device_capability(0), (str(e).strip().splitlines() or [type(e).__name__])[0][:120])
