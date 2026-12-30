"""Retry the whole clip on recoverable failures of optional Triton kernels."""

from subprocess import CalledProcessError

import torch
import triton

from . import Decline


def run_jit(kernel, grid, *args, **kwargs):
    try:
        kernel[grid](*args, **kwargs)
    except (torch.OutOfMemoryError, torch.AcceleratorError):
        # Let ComfyUI classify OOM and propagate device faults.
        raise
    except (triton.TritonError, CalledProcessError, RuntimeError) as exc:
        if isinstance(exc, RuntimeError):
            # Triton's compiler and launcher also raise plain RuntimeError.
            # Never retry a poisoned CUDA context or an unrelated runtime failure.
            message = str(exc).lower()
            if any(
                fault in message
                for fault in (
                    "out of memory",
                    "illegal memory access",
                    "illegal address",
                    "device-side assert",
                    "misaligned address",
                    "launch failure",
                )
            ) or not any(
                hint in message
                for hint in (
                    "compil",
                    "ptxas",
                    "passmanager::run failed",
                    "no kernel image",
                    "invalid device function",
                    "invalid configuration argument",
                    "too many resources requested",
                    "unsupported toolchain",
                )
            ):
                raise
        raise Decline(f"{kernel.__name__} unavailable ({type(exc).__name__})") from exc
