"""Runtime device abstraction: CUDA on NVIDIA machines, NPU on Ascend machines.

All engine / benchmark code should go through these helpers instead of calling
``torch.cuda`` / ``torch.npu`` directly, so the same source runs on both
backends without edits. Selection is automatic at import time:

1. ``torch.cuda.is_available()`` (NVIDIA GPU, the project's original target)
2. ``torch.npu.is_available()`` (Ascend NPU via torch_npu)
3. neither -> CPU-only fallback
"""
import torch

try:
    import torch_npu  # noqa: F401  (registers the torch.npu module)
    _npu_available = getattr(torch, "npu", None) is not None and torch.npu.is_available()
except Exception:
    _npu_available = False

_cuda_available = torch.cuda.is_available()

if _cuda_available:
    DEVICE_TYPE = "cuda"
    _dev = torch.cuda
elif _npu_available:
    DEVICE_TYPE = "npu"
    _dev = torch.npu
else:
    DEVICE_TYPE = "cpu"
    _dev = None


def device_str(rank: int = 0) -> str:
    """Device string for torch APIs, e.g. 'cuda:0' or 'npu:0'."""
    return f"{DEVICE_TYPE}:{rank}"


def get_device_module():
    """The torch.cuda / torch.npu module of the active backend."""
    assert _dev is not None, "no CUDA/NPU accelerator available"
    return _dev


def is_available() -> bool:
    return _dev is not None


def is_npu() -> bool:
    return DEVICE_TYPE == "npu"


def is_cuda() -> bool:
    return DEVICE_TYPE == "cuda"


# ---- thin wrappers that keep CPU-only machines working ----

def synchronize():
    if _dev is not None:
        _dev.synchronize()


def set_device(rank: int = 0):
    if _dev is not None:
        _dev.set_device(rank)


def current_device() -> int:
    return _dev.current_device() if _dev is not None else -1


def empty_cache():
    if _dev is not None:
        _dev.empty_cache()


def reset_peak_memory_stats():
    if _dev is not None:
        _dev.reset_peak_memory_stats()


def memory_stats() -> dict:
    return _dev.memory_stats()


def mem_get_info():
    return _dev.mem_get_info()


def to_device(tensor: torch.Tensor, rank: int = 0, non_blocking: bool = False) -> torch.Tensor:
    """Move a (possibly pinned) CPU tensor onto the active accelerator."""
    if _dev is None:
        return tensor
    return tensor.to(device_str(rank), non_blocking=non_blocking)


def make_graph():
    """New graph object for graph capture (torch.cuda.CUDAGraph / torch.npu.NPUGraph)."""
    return torch.cuda.CUDAGraph() if DEVICE_TYPE == "cuda" else torch.npu.NPUGraph()