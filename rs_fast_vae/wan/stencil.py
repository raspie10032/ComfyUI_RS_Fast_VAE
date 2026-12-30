"""Spatial convolution with virtual borders and explicit BF16 rounding."""

import torch
import triton
import triton.language as tl

from .aot import launch
from .fast_ops import _activate, _bf, _split_lanes


@triton.jit
def _apply_three(z0, z1, z2, Gamma, n, M: tl.constexpr, N: tl.constexpr, D: tl.constexpr):
    total = tl.full((M, 16), 0.0, tl.float32)
    for value in tl.static_range(3):
        z = z0 if value == 0 else z1 if value == 1 else z2
        if N == 32:
            u0, u1 = _split_lanes(z, M, 32)
            total += u0 * u0
            total += u1 * u1
        else:
            a, b = _split_lanes(z, M, 64)
            a0, a1 = _split_lanes(a, M, 32)
            b0, b1 = _split_lanes(b, M, 32)
            total += a0 * a0
            total += a1 * a1
            total += b0 * b0
            total += b1 * b1
    SCALE: tl.constexpr = 9.797958971132712 if D == 96 else 13.856406460551018
    a02, a13 = _split_lanes(total, M, 16)
    a0, a1 = _split_lanes(a02, M, 8)
    a2, a3 = _split_lanes(a13, M, 8)
    v = ((a0 + a1) + a2) + a3
    v0, v1 = _split_lanes(v, M, 4)
    u0, u1 = tl.split(v0 + v1)
    rms = tl.maximum(_bf(tl.sqrt_rn(u0 + u1)), 1.0018652574217413e-12)
    z0 = _activate(
        _bf(
            _bf(_bf(tl.div_rn(z0, rms[:, None])) * SCALE)
            * tl.load(Gamma + n).to(tl.float32)[None, :]
        )
        + 0.0
    )
    z1 = _activate(
        _bf(
            _bf(_bf(tl.div_rn(z1, rms[:, None])) * SCALE)
            * tl.load(Gamma + n + N).to(tl.float32)[None, :]
        )
        + 0.0
    )
    z2 = _activate(
        _bf(
            _bf(_bf(tl.div_rn(z2, rms[:, None])) * SCALE)
            * tl.load(Gamma + n + N * 2).to(tl.float32)[None, :]
        )
        + 0.0
    )
    return z0, z1, z2


# Reuse one input tile for all three equal output groups. Fold RMS and
# SiLU into the store only when the native reduction is 16 lanes.
@triton.jit
def _conv_three(
    X,
    Weight,
    Bias,
    Skip,
    Out,
    Gamma,
    DUAL: tl.constexpr,
    H,
    W,
    C: tl.constexpr,
    D: tl.constexpr,
    STRIDE: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    NSTAGE: tl.constexpr,
):
    tl.static_assert(N * 3 == D and (N == 32 or N == 64))
    # Input and output NHWC. STRIDE -2 incorporates a nearest-exact expansion.
    OH = H * 2 if STRIDE == -2 else H // STRIDE
    OW = W * 2 if STRIDE == -2 else W // STRIDE
    m = tl.program_id(0) * M + tl.arange(0, M)
    n = tl.arange(0, N)
    k = tl.arange(0, K)
    y = m // OW
    x = m % OW
    if STRIDE == 2:
        y = y * 2 + 1
        x = x * 2 + 1
    acc = tl.full((M, N), 0.0, tl.float32)
    acc1 = tl.full((M, N), 0.0, tl.float32)
    acc2 = tl.full((M, N), 0.0, tl.float32)
    for j in tl.range(0, C // K * 9, num_stages=NSTAGE):
        ky = j % 9 // 3
        kx = j % 3
        iy = y + ky - 1
        ix = x + kx - 1
        if STRIDE == -2:
            iy = iy >> 1
            ix = ix >> 1
        mask = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
        src = (iy * W + ix) * C + (j // 9) * K
        a = tl.load(X + src[:, None] + k[None, :], mask=mask[:, None], other=0.0)

        ptr = Weight + j * K * D + k[:, None] * D + n[None, :]
        b = tl.load(ptr)
        acc = tl.dot(a, b, acc)
        b = tl.load(ptr + N)
        acc1 = tl.dot(a, b, acc1)
        b = tl.load(ptr + N * 2)
        acc2 = tl.dot(a, b, acc2)
    p = m[:, None] * D + n[None, :]
    live = m[:, None] < OH * OW
    z0 = _bf(_bf(acc) + tl.load(Bias + n).to(tl.float32)[None, :])
    z1 = _bf(_bf(acc1) + tl.load(Bias + n + N).to(tl.float32)[None, :])
    z2 = _bf(_bf(acc2) + tl.load(Bias + n + N * 2).to(tl.float32)[None, :])
    if Skip is not None:
        z0 = _bf(z0 + tl.load(Skip + p, live, other=0.0).to(tl.float32))
        z1 = _bf(z1 + tl.load(Skip + p + N, live, other=0.0).to(tl.float32))
        z2 = _bf(z2 + tl.load(Skip + p + N * 2, live, other=0.0).to(tl.float32))
    if DUAL:
        # Only the matching row of this private residual is read here.
        tl.store(Skip + p, z0, mask=live)
        tl.store(Skip + p + N, z1, mask=live)
        tl.store(Skip + p + N * 2, z2, mask=live)
    if Gamma is not None:
        z0, z1, z2 = _apply_three(z0, z1, z2, Gamma, n, M, N, D)
    tl.store(Out + p, z0, mask=live)
    tl.store(Out + p + N, z1, mask=live)
    tl.store(Out + p + N * 2, z2, mask=live)


@triton.jit
def _conv(
    X,
    Weight,
    Bias,
    Skip,
    Out,
    H,
    W,
    C: tl.constexpr,
    D: tl.constexpr,
    STRIDE: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PARTS: tl.constexpr,
    NSTAGE: tl.constexpr,
):
    # Input and output NHWC. STRIDE -2 incorporates a nearest-exact expansion.
    OH = H * 2 if STRIDE == -2 else H // STRIDE
    OW = W * 2 if STRIDE == -2 else W // STRIDE
    m = tl.program_id(0) * M + tl.arange(0, M)
    n = tl.program_id(1) * N + tl.arange(0, N)
    k = tl.arange(0, K)
    y = m // OW
    x = m % OW
    if STRIDE == 2:
        y = y * 2 + 1
        x = x * 2 + 1
    # Match native split-K including the order of the final FP32 additions.
    # Keep partials in registers, without allocating partial output planes.
    acc = tl.full((M, N), 0.0, tl.float32)
    for part in tl.static_range(PARTS):
        lane = (part * 2) % 3 if PARTS == 3 and STRIDE == 1 else part
        partial = tl.full((M, N), 0.0, tl.float32)
        for step in tl.range(0, ((C // K + PARTS - 1 - lane) // PARTS) * 9, num_stages=NSTAGE):
            j = (step // 9 * PARTS + lane) * 9 + step % 9 if PARTS != 1 else step
            ky = j % 9 // 3
            kx = j % 3
            iy = y + ky - 1
            ix = x + kx - 1
            if STRIDE == -2:
                iy = iy >> 1
                ix = ix >> 1
            mask = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
            src = (iy * W + ix) * C + (j // 9) * K
            a = tl.load(X + src[:, None] + k[None, :], mask=mask[:, None], other=0.0)
            b = tl.load(
                Weight + j * K * D + k[:, None] * D + n[None, :], mask=n[None, :] < D, other=0.0
            )
            partial = tl.dot(a, b, partial)
        if part == 0:
            acc = partial
        else:
            acc = acc + partial
    p = m[:, None] * D + n[None, :]
    live = (m[:, None] < OH * OW) & (n[None, :] < D)
    z = acc.to(tl.bfloat16)
    if Bias is not None:
        z = (
            z.to(tl.float32) + tl.load(Bias + n, mask=n < D, other=0.0).to(tl.float32)[None, :]
        ).to(tl.bfloat16)
    if Skip is not None:
        z = (z.to(tl.float32) + tl.load(Skip + p, mask=live, other=0.0).to(tl.float32)).to(
            tl.bfloat16
        )
    tl.store(Out + p, z, mask=live)


def spatial_conv(x, weight, bias, skip=None, stride=1, group=32, *, gamma=None, parts=1):
    """x is an NHWC-backed NCHW tensor. Compute the biased convolution before adding skip."""
    b, c, h, w = x.shape
    d = weight.size(0)
    if (
        b != 1
        or not x.is_contiguous(memory_format=torch.channels_last)
        or weight.shape != (d, c, 3, 3)
        or not x.is_cuda
        or weight.device != x.device
        or weight.dtype != x.dtype
        or x.dtype != torch.bfloat16
        or bias is None
        or bias.shape != (d,)
        or not bias.is_contiguous()
        or bias.device != x.device
        or bias.dtype != x.dtype
        or group not in (16, 32, 64)
        or ((group == 16) != (c == 16))
        or parts not in (1, 2, 3)
        or (parts > 1 and (group != 64 or d != 384 or c not in (192, 384)))
        or c % group
        or (stride, c, d)
        not in (
            (1, 16, 384),
            (1, 96, 3),
            (1, 96, 96),
            (1, 96, 192),
            (1, 192, 384),
            (1, 384, 32),
            (1, 192, 192),
            (1, 384, 384),
            (-2, 192, 96),
            (-2, 384, 192),
            (2, 96, 96),
            (2, 192, 192),
            (2, 384, 384),
        )
        or (stride == 2 and (h % 2 or w % 2))
        or (
            skip is not None
            and (
                stride != 1
                or skip.shape != (1, d, h, w)
                or not skip.is_contiguous(memory_format=torch.channels_last)
                or skip.device != x.device
                or skip.dtype != x.dtype
            )
        )
    ):
        raise ValueError("unexpected spatial convolution")
    oh, ow = (2 * h, 2 * w) if stride == -2 else (h // stride, w // stride)
    if max(h * w * c, oh * ow * d) >= 2**31 or min(oh, ow) == 0:
        raise ValueError("invalid spatial extent")
    # cuDNN walks channel groups of 32 or 64 first, then kernel row, column, lane.
    # Keep this order even on boundaries. Select output tiling separately.
    packed = weight.reshape(d, c // group, group, 3, 3).permute(1, 3, 4, 2, 0).contiguous()
    out = torch.empty(
        (1, d, oh, ow), device=x.device, dtype=x.dtype, memory_format=torch.channels_last
    )
    ada = torch.cuda.get_device_capability(x.device) == (8, 9)
    if gamma is not None and (
        d not in (96, 192)
        or stride != 1
        or gamma.numel() != d
        or gamma.device != x.device
        or gamma.dtype != x.dtype
        or not gamma.is_contiguous()
        or oh * ow % 4
    ):
        raise ValueError("unsupported fused normalization")
    if (d == 96 and (stride != 2 or not ada)) or (d == 192 and gamma is not None):
        block = (128 if ada else 64) if d == 96 else 32
        side = skip if skip is not None and gamma is not None else None
        launch(_conv_three, (triton.cdiv(oh * ow, block),))(
            x,
            packed,
            bias,
            skip,
            out,
            gamma,
            side is not None,
            h,
            w,
            c,
            d,
            stride,
            block,
            d // 3,
            group,
            3,
            num_warps=4 if d == 192 or ada or stride == -2 else 2,
            num_stages=1,
            enable_fp_fusion=False,
        )
        return (side, out) if side is not None else out
    m, n, warp, stages = 128, 128, 4, 3
    if d == 3:
        n = 16
    elif d == 32:
        m, n, warp = 128, 32, 4
    elif d == 384:
        m = 128 if ada else 64
    elif d == 192 and stride == 2:
        n = 128 if ada else 64
    elif d == 192 and not ada and group == 64:
        n = 64
    elif d == 192:
        m, n, warp = (256, 64, 4) if ada else (128, 64, 2)
    if parts > 1:
        m, n = 64, 64
    launch(_conv, (triton.cdiv(oh * ow, m), triton.cdiv(d, n)))(
        x,
        packed,
        bias,
        skip,
        out,
        h,
        w,
        c,
        d,
        stride,
        m,
        n,
        group,
        parts,
        stages,
        num_warps=warp,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _shortcut(
    X,
    W,
    Bias,
    Y,
    H,
    C: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
):
    i = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.program_id(1) * N + tl.arange(0, N)
    k = tl.arange(0, K)
    r = tl.full((M, N), 0.0, tl.float32)
    for d in range(C // K):
        a = tl.load(X + i[:, None] * C + k[None, :] + d * K, mask=i[:, None] < H, other=0.0)
        b = tl.load(W + j[None, :] * C + k[:, None] + d * K)
        r = tl.dot(a, b, r)
    z = r.to(tl.bfloat16).to(tl.float32) + tl.load(Bias + j).to(tl.float32)[None, :]
    tl.store(Y + i[:, None] * D + j[None, :], z, mask=i[:, None] < H)


def shortcut_projection(x, weight, bias):
    # Pointwise channel expansion. Omit the temporary unbiased tensor but
    # keep the exact intermediate precision of ComfyUI's Conv3d.
    b, c, t, h, w = x.shape
    d = 2 * c
    if (
        b != 1
        or t != 1
        or c not in (96, 192)
        or h * w * d >= 2**31
        or not x.is_contiguous(memory_format=torch.channels_last_3d)
        or weight.shape != (d, c, 1, 1, 1)
        or not weight.is_contiguous()
        or bias is None
        or bias.shape != (d,)
        or not bias.is_contiguous()
        or not (x.device == weight.device == bias.device and x.is_cuda)
        or not (x.dtype == weight.dtype == bias.dtype == torch.bfloat16)
    ):
        raise ValueError("Unexpected shortcut projection")
    y = torch.empty(
        (b, d, t, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last_3d
    )
    n = 64 if c == 96 else 128
    launch(_shortcut, (triton.cdiv(h * w, 128), d // n))(
        x, weight, bias, y, h * w, c, d, 128, n, 32, num_warps=4, enable_fp_fusion=False
    )
    return y


def pointwise(x, weight, bias):
    # The 1x1 channel MMA has a single, ordered K reduction, including
    # the BF16 boundary before the bias. No cuDNN plan is needed.
    b, c, h, w = x.shape
    d = weight.size(0)
    if (
        b != 1
        or (c, d) not in ((16, 16), (32, 32), (384, 1152), (384, 384))
        or not x.is_contiguous(memory_format=torch.channels_last)
        or weight.numel() != c * d
        or not weight.is_contiguous()
        or bias is None
        or bias.shape != (d,)
        or not bias.is_contiguous()
        or not x.device == weight.device == bias.device
        or not x.is_cuda
        or not x.dtype == weight.dtype == bias.dtype == torch.bfloat16
        or h * w * max(c, d) >= 2**31
    ):
        raise ValueError("Unsupported pointwise projection")
    y = torch.empty((1, d, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    n = min(d, 128)
    launch(_shortcut, (triton.cdiv(h * w, 128), d // n))(
        x, weight, bias, y, h * w, c, d, 128, n, min(c, 32), num_warps=4, enable_fp_fusion=False
    )
    return y
