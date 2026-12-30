"""Ordered RGB input projection for the single-frame BF16 encoder."""

import torch
import triton
import triton.language as tl

from .aot import launch
from .fast_ops import _bf
from .stencil import _apply_three


@triton.jit
def _rgb_dual(X, W, Bias, Gamma, Out, Pre, H, Width, B: tl.constexpr):
    p = tl.program_id(0) * B + tl.arange(0, B)
    n = tl.arange(0, 32)
    y = p // Width
    x = p % Width
    acc0 = tl.full((B, 32), 0.0, tl.float32)
    acc1 = tl.full((B, 32), 0.0, tl.float32)
    acc2 = tl.full((B, 32), 0.0, tl.float32)
    for i in tl.static_range(27):
        yy = y + ((i // 3) % 3) - 1
        xx = x + (i % 3) - 1
        valid = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < Width)
        pix = tl.load(X + (yy * Width + xx) * 3 + i // 9, mask=valid, other=0.0).to(tl.float32)
        ptr = W + i * 96 + n
        acc0 = tl.fma(pix[:, None], tl.load(ptr).to(tl.float32)[None, :], acc0)
        acc1 = tl.fma(pix[:, None], tl.load(ptr + 32).to(tl.float32)[None, :], acc1)
        acc2 = tl.fma(pix[:, None], tl.load(ptr + 64).to(tl.float32)[None, :], acc2)
    z0 = _bf(_bf(acc0) + tl.load(Bias + n).to(tl.float32)[None, :])
    z1 = _bf(_bf(acc1) + tl.load(Bias + n + 32).to(tl.float32)[None, :])
    z2 = _bf(_bf(acc2) + tl.load(Bias + n + 64).to(tl.float32)[None, :])
    off = p[:, None] * 96 + n[None, :]
    tl.store(Out + off, z0)
    tl.store(Out + off + 32, z1)
    tl.store(Out + off + 64, z2)
    r0, r1, r2 = _apply_three(z0, z1, z2, Gamma, n, B, 32, 96)
    tl.store(Pre + off, r0)
    tl.store(Pre + off + 32, r1)
    tl.store(Pre + off + 64, r2)


@triton.jit
def _rgb(X, W, Bias, Out, H, Width, B: tl.constexpr, N: tl.constexpr):
    p = tl.program_id(0) * B + tl.arange(0, B)
    n = tl.program_id(1) * N + tl.arange(0, N)
    y = p // Width
    x = p % Width
    acc = tl.full((B, N), 0.0, tl.float32)
    # Match the C, row, column order of the direct 3-channel convolution.
    # Keep each dot sequential and parallelize only pixels and output channels.
    for i in tl.static_range(27):
        yy = y + ((i // 3) % 3) - 1
        xx = x + (i % 3) - 1
        valid = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < Width)
        pix = tl.load(X + (yy * Width + xx) * 3 + i // 9, mask=valid, other=0.0).to(tl.float32)
        weight = tl.load(W + i * 96 + n).to(tl.float32)
        acc = tl.fma(pix[:, None], weight[None, :], acc)
    # ATen applies bias after the BF16 convolution output has rounded.
    b = tl.load(Bias + n).to(tl.float32)
    a = acc.to(tl.bfloat16).to(tl.float32) + b[None, :]
    tl.store(Out + p[:, None] * 96 + n[None, :], a)


# Ada uses an MMA for each spatial tap with zero-filled channel lanes.
# Do not extend the image or merge consecutive taps into one reduction.
@triton.jit
def _rgbmm(X, W, Bias, Out, H, Width, M: tl.constexpr, N: tl.constexpr, L: tl.constexpr):
    i = tl.program_id(0) * M + tl.arange(0, M)
    n = tl.program_id(1) * N + tl.arange(0, N)
    k = tl.arange(0, L)
    y = i // Width
    x = i % Width
    acc = tl.full((M, N), 0.0, tl.float32)
    for j in tl.static_range(9):
        yy = y + (j // 3) - 1
        xx = x + (j % 3) - 1
        mask = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < Width)
        a = tl.load(
            X + (yy * Width + xx)[:, None] * 3 + k[None, :],
            mask=mask[:, None] & (k[None, :] < 3),
            other=0.0,
        )
        b = tl.load(W + (j * L + k[:, None]) * 96 + n[None, :], mask=n[None, :] < 96, other=0.0)
        acc = tl.dot(a, b, acc)
    z = (
        acc.to(tl.bfloat16).to(tl.float32)
        + tl.load(Bias + n, mask=n < 96, other=0.0).to(tl.float32)[None, :]
    )
    tl.store(
        Out + i[:, None] * 96 + n[None, :], z, mask=(i[:, None] < H * Width) & (n[None, :] < 96)
    )


def rgb_projection(x, packed, bias, gamma=None):
    h, width = x.shape[-2:]
    if (
        x.shape != (1, 3, 1, h, width)
        or not x.is_contiguous(memory_format=torch.channels_last_3d)
        or packed.shape != (3, 3, 3, 96)
        or not packed.is_contiguous()
        or not (x.dtype == packed.dtype == bias.dtype == torch.bfloat16)
        or not (x.is_cuda and x.device == packed.device == bias.device)
        or bias.shape != (96,)
        or not bias.is_contiguous()
        or h * width == 0
        or h * width % 32
        or h * width * 96 >= 2**31
    ):
        raise ValueError("unexpected RGB input projection")
    out = torch.empty(
        (1, 96, 1, h, width), device=x.device, dtype=x.dtype, memory_format=torch.channels_last_3d
    )
    if torch.cuda.get_device_capability(x.device) == (8, 9):
        weight = torch.nn.functional.pad(packed.permute(1, 2, 0, 3), (0, 0, 0, 13)).contiguous()
        launch(_rgbmm, (triton.cdiv(h * width, 64), 1))(
            x, weight, bias, out, h, width, 64, 128, 16, num_warps=4, enable_fp_fusion=False
        )
        return out
    if gamma is not None:
        if (
            gamma.device != x.device
            or gamma.dtype != x.dtype
            or not gamma.is_contiguous()
            or gamma.numel() != 96
        ):
            raise ValueError("Unexpected gamma")
        pre = torch.empty_like(out)
        launch(_rgb_dual, (h * width // 16,))(
            x, packed, bias, gamma, out, pre, h, width, 16, num_warps=2, enable_fp_fusion=False
        )
        return out, pre
    launch(_rgb, (h * width // 32, 3))(
        x, packed, bias, out, h, width, 32, 32, num_warps=4, enable_fp_fusion=False
    )
    return out
