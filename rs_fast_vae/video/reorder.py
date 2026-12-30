"""Dense NDHWC <-> NCDHW for a single volume, optionally adding a residual."""

import torch
import triton
import triton.language as tl

from . import require
from .jit import run_jit


@triton.jit
def _transpose(
    X, Skip, Y, N, C: tl.constexpr, BP: tl.constexpr, BC: tl.constexpr, TO_LAST: tl.constexpr
):
    p = tl.program_id(0) * BP + tl.arange(0, BP)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    ix = p[:, None] * C + c[None, :]
    iy = c[:, None] * N + p[None, :]
    if TO_LAST:
        a = tl.load(X + iy, p[None, :] < N, other=0.0)
        tl.store(Y + ix, tl.trans(a), p[:, None] < N)
    else:
        a = tl.trans(tl.load(X + ix, p[:, None] < N, other=0.0))
        if Skip is not None:
            a = a.to(tl.float32) + tl.load(Skip + iy, p[None, :] < N, other=0.0).to(tl.float32)
        tl.store(Y + iy, a, p[None, :] < N)


def transpose(x, last, skip=None):
    b, c, t, h, w = x.shape
    n = t * h * w
    require(b == 1 and c % 32 == 0 and n * c < 2**31)
    require(
        x.is_contiguous(memory_format=torch.contiguous_format if last else torch.channels_last_3d)
    )
    if skip is not None:
        require(not last and skip.shape == x.shape and skip.is_contiguous())
    fmt = torch.channels_last_3d if last else torch.contiguous_format
    y = torch.empty_like(x, memory_format=fmt)
    run_jit(
        _transpose,
        (triton.cdiv(n, 64), c // 64 if c % 64 == 0 else c // 32),
        x,
        skip,
        y,
        n,
        c,
        64,
        64 if c % 64 == 0 else 32,
        last,
        num_warps=4,
    )
    return y
