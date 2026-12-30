import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .aot import launch


@triton.jit
def _split_lanes(x, B: tl.constexpr, C: tl.constexpr):
    return tl.split(tl.trans(tl.reshape(x, (B, 2, C // 2)), 0, 2, 1))


@triton.jit
def _bf(v):
    return v.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _activate(v):
    return tl.div_rn(v, 1.0 + libdevice.exp(-v))


@triton.jit
def _read(X, idx, valid):
    if valid is not None:
        return tl.load(X + idx, mask=valid, other=0.0).to(tl.float32)
    return tl.load(X + idx).to(tl.float32)


@triton.jit
def _norm_act(
    X,
    Gamma,
    Bias,
    Out,
    S,
    N,
    TAIL: tl.constexpr,
    C: tl.constexpr,
    B: tl.constexpr,
    FUSE: tl.constexpr,
    LANES: tl.constexpr,
):
    # Mirror ATen Reduce.cuh: four accumulators per channel group. NCHW
    # output vector widths of 4, 2 and 1 give 4, 8 and 16 groups respectively.
    row = tl.program_id(0) * B + tl.arange(0, B)
    valid = (row < N)[:, None] if TAIL else None
    lane = tl.arange(0, LANES)
    idx = row[:, None] * C + lane[None, :]
    total = tl.full((B, LANES), 0.0, tl.float32)
    for i in tl.static_range(C // LANES):
        a = _read(X, idx + LANES * i, valid)
        if Bias is not None:
            a = _bf(a + tl.load(Bias + lane + LANES * i).to(tl.float32)[None, :])
        total += a * a
    a02, a13 = _split_lanes(total, B, LANES)
    a0, a1 = _split_lanes(a02, B, LANES // 2)
    a2, a3 = _split_lanes(a13, B, LANES // 2)
    v = ((a0 + a1) + a2) + a3
    if LANES == 64:
        lo16, hi16 = _split_lanes(v, B, 16)
        v = lo16 + hi16
    if LANES >= 32:
        lo8, hi8 = _split_lanes(v, B, 8)
        v = lo8 + hi8
    p, q = _split_lanes(v, B, 4)
    u, w = tl.split(p + q)
    rms = tl.maximum(_bf(tl.sqrt_rn(u + w)), 1.0018652574217413e-12)
    for i in tl.static_range(C // LANES):
        val = _read(X, idx + LANES * i, valid)
        if Bias is not None:
            val = _bf(val + tl.load(Bias + lane + LANES * i).to(tl.float32)[None, :])
        gamma = tl.load(Gamma + lane + LANES * i).to(tl.float32)
        div = _bf(tl.div_rn(val, rms[:, None]))
        g = _bf(_bf(div * S) * gamma[None, :]) + 0.0
        if FUSE:
            g = _activate(g)
        tl.store(Out + idx + LANES * i, g, mask=valid)


def run(x, m, act=True, bias=None, *, nchw_reduction=False, fresh=False):
    c = x.size(1)
    fmt = torch.channels_last_3d if x.ndim == 5 else torch.channels_last
    if (
        c not in (96, 192, 384)
        or x.numel() == 0
        or x.numel() >= 2**31
        or not x.is_contiguous(memory_format=fmt)
        or x.stride(1) != 1
        or (
            bias is not None
            and (
                bias.shape != (c,)
                or bias.dtype != x.dtype
                or bias.device != x.device
                or not bias.is_contiguous()
            )
        )
        or not m.gamma.is_contiguous()
        or m.gamma.numel() != c
    ):
        raise ValueError("unsupported normalization layout")
    # A caller may donate the fresh conv result, never a residual or user input.
    out = x if fresh or bias is not None else torch.empty_like(x)
    n = x.numel() // c
    lanes = 16
    if nchw_reduction and c == 384 and n % 4:
        lanes = 64 if n % 2 else 32
    launch(_norm_act, (triton.cdiv(n, 16),))(
        x,
        m.gamma,
        bias,
        out,
        m.scale,
        n,
        n % 16 != 0,
        c,
        16,
        act,
        lanes,
        enable_fp_fusion=False,
        num_warps=4,
    )
    return out
