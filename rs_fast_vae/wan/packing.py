"""Pack the key and value tiles directly from a strided QKV projection."""

import torch
import triton
import triton.language as tl

from .aot import launch


@triton.jit
def _key(X, Out, N, S: tl.constexpr):
    # 32 rows x 32 channels. One tile maps to four contiguous 256-element spans.
    t = tl.program_id(0)
    i = tl.arange(0, 1024)
    row = t // 12 * 32 + i // 2 % 4 * 8 + i // 32 % 8
    col = t % 12 * 32 + i // 256 * 8 + i // 8 % 4 * 2 + i % 2
    tl.store(Out + t * 1024 + i, tl.load(X + row * S + col, row < N, other=0.0))


@triton.jit
def _value(X, Out, N, S: tl.constexpr):
    # 8 rows x 128 channels. Each of four warps reads one 8x32 fragment.
    t = tl.program_id(0)
    i = tl.arange(0, 1024)
    row = t // 3 * 8 + i // 8 % 4 * 2 + i % 2
    col = t % 3 * 128 + i // 256 * 32 + i // 2 % 4 * 8 + i // 32 % 8
    dst = (t // 48 * 12 + t % 3 * 4 + i // 256) * 4096 + t // 3 % 16 * 256 + i % 256
    tl.store(Out + dst, tl.load(X + row * S + col, row < N, other=0.0))


def direct_pack(k, v):
    n = k.size(0)
    padded = triton.cdiv(n, 128) * 128
    if (
        k.shape != (n, 384)
        or v.shape != k.shape
        or k.device != v.device
        or not k.is_cuda
        or k.dtype != torch.bfloat16
        or v.dtype != k.dtype
        or n <= 0
        or padded * max(k.stride(0), v.stride(0), 384) >= 2**31
        or k.stride(1) != 1
        or v.stride(1) != 1
        or k.stride(0) not in (384, 1152)
        or v.stride(0) not in (384, 1152)
    ):
        raise ValueError("Invalid QKV layout")
    a = k.new_empty((padded, 384))
    b = v.new_empty((padded, 384))
    launch(_key, (padded // 32 * 12,))(k, a, n, k.stride(0))
    launch(_value, (padded // 8 * 3,))(v, b, n, v.stride(0))
    return a, b
