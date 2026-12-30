"""AOT-only spatial kernels selected by the host reduction and tensor layout.

No launch for unsupported plans. Keep each 64-channel partial and the next
merge in FP32 registers and convert exactly once, before the native bias.
"""

import torch
import triton
import triton.language as tl

from .wan.aot import OnePass, UnsupportedKernel, use_kernels


@triton.jit
def _tile(H, L, M: tl.constexpr, N: tl.constexpr, D: tl.constexpr, PERMUTE: tl.constexpr):
    # Adjacent programs share an input tile. With complete tiles, traverse
    # down a column to reuse the vertical halo. K and filter order never change.
    if PERMUTE:
        pid = tl.program_id(0)
        pixel = pid // tl.cdiv(D, N)
        channel = pid % tl.cdiv(D, N)
        if L % M == 0 and L > M:
            pixel = (pixel % H) * (L // M) + pixel // H
    else:
        pixel = tl.program_id(0)
        channel = tl.program_id(1)
    return pixel * M + tl.arange(0, M), channel * N + tl.arange(0, N)


@triton.jit
def split_conv(X, W, Y, H, L, C: tl.constexpr, D: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    p, n = _tile(H, L, M, N, D, True)
    y = p // L
    x = p % L
    acc = tl.full((M, N), 0.0, tl.float32)
    for g in range((C + 63) // 64):
        k = g * 64 + tl.arange(0, 64)
        t = tl.full((M, N), 0.0, tl.float32)
        for i in tl.static_range(9):
            iy = y + i // 3 - 1
            ix = x + i % 3 - 1
            live = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < L)
            a = tl.load(
                X + ((iy * L + ix) * C)[:, None] + k[None, :], live[:, None] & (k[None, :] < C), 0.0
            )
            b = tl.load(
                W + (n[None, :] * 9 + i) * C + k[:, None], (n[None, :] < D) & (k[:, None] < C), 0.0
            )
            t = tl.dot(a, b, t)
        acc += t
    tl.store(Y + p[:, None] * D + n[None, :], acc, (p[:, None] < H * L) & (n[None, :] < D))


@triton.jit
def interleaved(
    X,
    W,
    Y,
    H,
    L,
    C: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PARTS: tl.constexpr,
):
    p, n = _tile(H, L, M, N, D, PARTS == 3 and D == 576)
    y = p // L
    x = p % L
    acc = tl.full((M, N), 0.0, tl.float32)
    # cuDNN feeds 64-channel groups round-robin to independent accumulators.
    # The final FP32 reduction reads lane 0, then 2, then 1 in the three-part case.
    for g in tl.static_range(PARTS):
        lane = (2 * g) % 3 if PARTS == 3 else g
        t = tl.full((M, N), 0.0, tl.float32)
        for j in tl.range(0, ((C // K + PARTS - 1 - lane) // PARTS) * 9):
            k = (lane + (j // 9) * PARTS) * K + tl.arange(0, K)
            iy = y + j % 9 // 3 - 1
            ix = x + j % 3 - 1
            live = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < L)
            a = tl.load(X + ((iy * L + ix) * C)[:, None] + k[None, :], live[:, None], 0.0)
            b = tl.load(W + (n[None, :] * 9 + j % 9) * C + k[:, None], n[None, :] < D, 0.0)
            t = tl.dot(a, b, t)
        acc += t
    tl.store(Y + p[:, None] * D + n[None, :], acc, (p[:, None] < H * L) & (n[None, :] < D))


@triton.jit
def conv_up(X, W, Y, H, L, C: tl.constexpr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    p = tl.program_id(0) * M + tl.arange(0, M)
    n = tl.program_id(1) * N + tl.arange(0, N)
    y = p // (2 * L)
    x = p % (2 * L)
    acc = tl.full((M, N), 0.0, tl.float32)
    for j in tl.range(0, ((C + K - 1) // K) * 9):
        k = (j // 9) * K + tl.arange(0, K)
        iy = (y + j % 9 // 3 - 1) >> 1
        ix = (x + j % 3 - 1) >> 1
        live = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < L)
        a = tl.load(
            X + ((iy * L + ix) * C)[:, None] + k[None, :], live[:, None] & (k[None, :] < C), 0.0
        )
        b = tl.load(
            W + (n[None, :] * 9 + j % 9) * C + k[:, None], (n[None, :] < C) & (k[:, None] < C), 0.0
        )
        acc = tl.dot(a, b, acc)
    tl.store(Y + p[:, None] * C + n[None, :], acc, (p[:, None] < H * L * 4) & (n[None, :] < C))


# All entries are channel geometries of a compiled operator. No model IDs or image sizes.
SPLITS = {(288, 288, 5), (576, 576, 3), (576, 288, 3), (1152, 576, 3), (576, 576, 2)}


def dispatch(run, x, weight, out, up, parts=1):
    c, h, w = x.size(1), x.size(-2), x.size(-1)
    d = weight.size(0)
    if up:
        run(
            conv_up,
            (triton.cdiv(h * w * 4, 64), triton.cdiv(c, 64)),
            (x, weight, out, h, w, c, 64, 64, 64),
            {"num_warps": 4, "num_stages": 3, "enable_fp_fusion": False},
        )
    elif parts in (2, 3):
        grid = (triton.cdiv(h * w, 64), triton.cdiv(d, 64))
        run(
            interleaved,
            (grid[0] * grid[1],) if parts == 3 and d == 576 else grid,
            (x, weight, out, h, w, c, d, 64, 64, 64, parts),
            {"num_warps": 4, "num_stages": 3, "enable_fp_fusion": False},
        )
    else:
        run(
            split_conv,
            (triton.cdiv(h * w, 64) * triton.cdiv(c, 64),),
            (x, weight, out, h, w, c, c, 64, 64),
            {"num_warps": 4, "num_stages": 1, "enable_fp_fusion": False},
        )


def supported(t, *, narrow=False):
    return (
        t.is_cuda
        and not torch.version.hip
        and t.dtype == torch.bfloat16
        and torch.__version__ == "2.14.0+cu130"
        and triton.__version__ == "3.8.0"
        and torch.backends.cudnn.enabled
        and torch.backends.cudnn.version() == 92400
        and not torch.backends.cudnn.benchmark
        and not torch.backends.cudnn.deterministic
        and not torch.are_deterministic_algorithms_enabled()
        and not torch.is_autocast_enabled()
        and not torch.is_grad_enabled()
        and torch.cuda.current_device() == t.device.index
        and not torch.cuda.is_current_stream_capturing()
        and torch.cuda.get_device_capability(t.device)
        in (((8, 9), (12, 0)) if narrow else ((12, 0),))
    )


def apply(x, weight, up, parts=1):
    if (
        type(x) is not torch.Tensor
        or type(weight) is not torch.Tensor
        or x.ndim != (4 if up else 5)
        or weight.ndim != x.ndim
    ):
        return None
    d = weight.size(0)
    c = x.size(1)
    h, w = x.shape[-2:]
    fmt = torch.channels_last if up else torch.channels_last_3d
    if (
        x.shape[:-2] != ((1, c) if up else (1, c, 1))
        or weight.shape != ((c, c, 3, 3) if up else (d, c, 1, 3, 3))
        or ((c not in (288, 576) or parts != 1) if up else (c, d, parts) not in SPLITS)
        or min(h, w) < 2
        or (4 if up else 1) * h * w * c >= 2**30
        or not supported(x)
        or any(
            t.dtype != x.dtype
            or t.device != x.device
            or t.is_neg()
            or not t.is_contiguous(memory_format=fmt)
            or t.stride(1) != 1
            or t.data_ptr() % 32
            for t in (x, weight)
        )
    ):
        return None
    try:
        run = OnePass(x.device)
        out = torch.empty(
            (1, c, h * 2, w * 2) if up else (1, d, 1, h, w),
            dtype=x.dtype,
            device=x.device,
            memory_format=fmt,
        )
        dispatch(run, x, weight, out, up, parts)
        return out
    except (UnsupportedKernel, ImportError, AttributeError, OSError):
        return None


def narrow_conv(x, weight, bias):
    """Use an already compiled unsplit MMA with its own rounded bias store."""
    from .wan import stencil

    c = x.size(1)
    if (
        c not in (96, 192)
        or x.ndim != 5
        or x.shape[:3] != (1, c, 1)
        or weight.shape != (c, c, 1, 3, 3)
        or x.numel() >= 2**30
        or min(x.shape[-2:]) < 2
        or not supported(x, narrow=True)
        or any(
            t.device != x.device or t.dtype != x.dtype or t.is_neg() or t.data_ptr() % 32
            for t in (x, weight, bias)
        )
        or not x.is_contiguous(memory_format=torch.channels_last_3d)
        or not bias.is_contiguous()
        or bias.shape != (c,)
    ):
        return None
    try:
        with use_kernels(OnePass(x.device)):
            return stencil.spatial_conv(x.squeeze(2), weight.squeeze(2), bias, group=32).unsqueeze(
                2
            )
    except (UnsupportedKernel, ImportError, AttributeError, OSError):
        return None
