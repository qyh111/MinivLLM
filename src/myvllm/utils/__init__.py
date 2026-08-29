from .context import get_context, reset_context, set_context
from .device import (
    DEVICE_TYPE,
    current_device,
    device_str,
    empty_cache,
    get_device_module,
    is_available,
    is_cuda,
    is_npu,
    make_graph,
    mem_get_info,
    memory_stats,
    reset_peak_memory_stats,
    set_device,
    synchronize,
    to_device,
)
