"""Conditional torch.compile: enabled on CUDA, disabled on NPU.

``torch.compile`` decorators in the layers keep their original CUDA behaviour
(CUDA graphs of the upstream project) while avoiding NPU-specific Inductor
crashes / wrong codegen (e.g. NoTritonConfigsError on recompilation). Set
``MYVLLM_DISABLE_COMPILE=1`` to force eager everywhere.
"""
import os

import torch

from .device import is_npu


def maybe_compile(fn):
    if is_npu() or os.environ.get("MYVLLM_DISABLE_COMPILE"):
        return fn
    return torch.compile(fn)