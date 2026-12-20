"""Optional BF16 Hadamard kernel for the frozen E26 Indexer."""

import ctypes
from pathlib import Path

import torch

from bench.longbench.model import native

base = Path("build")
reference = native.hadamard


def load():
    launch = ctypes.CDLL(str(base / "hadamard.so")).launch_h128
    launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    launch.restype = ctypes.c_int

    def transform(x):
        if (
            not x.is_cuda
            or x.dtype != torch.bfloat16
            or x.size(-1) != 128
            or not x.is_contiguous()
            or not x.numel()
            or x.numel() // 128 > 2147483647
            or (torch.is_grad_enabled() and x.requires_grad)
            or torch.cuda.get_device_capability(x.device) != (8, 9)
        ):
            return reference(x)
        with torch.cuda.device(x.device):
            out = torch.empty_like(x)
            status = launch(
                x.data_ptr(),
                out.data_ptr(),
                x.numel() // 128,
                torch.cuda.current_stream(x.device).cuda_stream,
            )
            if status:
                raise RuntimeError(f"hadamard128 CUDA launch error {status}")
            return out

    return transform
