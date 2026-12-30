"""Channel-last bias, residual operations for native VAEs."""

import torch
import triton
import triton.language as tl

from .wan.aot import launch


@triton.jit
def _add_inplace(Y, Bias, Skip, N, C: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    a = tl.load(Y + i, i < N, other=0.0).to(tl.float32)
    b = tl.load(Bias + i % C).to(tl.float32)
    r = (a + b).to(Y.dtype.element_ty)
    if Skip is not None:
        s = tl.load(Skip + i, i < N, other=0.0).to(tl.float32)
        r = (r.to(tl.float32) + s).to(Y.dtype.element_ty)
    tl.store(Y + i, r, i < N)


def add_bias(y, bias, skip=None):
    fmt = torch.channels_last_3d if y.dim() == 5 else torch.channels_last
    if (
        not y.is_contiguous(memory_format=fmt)
        or y.numel() >= 2**31
        or bias.shape != (y.size(1),)
        or not bias.is_contiguous()
        or y.device != bias.device
        or y.dtype != bias.dtype
        or (
            skip is not None
            and (
                skip.shape != y.shape
                or skip.dtype != y.dtype
                or skip.device != y.device
                or not skip.is_contiguous(memory_format=fmt)
            )
        )
    ):
        raise ValueError("unsupported residual or bias")
    launch(_add_inplace, (triton.cdiv(y.numel(), 1024),))(y, bias, skip, y.numel(), y.size(1), 1024)
    return y
