"""Carried HunyuanVideo VAE: pack nearest-neighbor / activation, edges
and temporal context into a single channels-last 3D convolution input.
The GroupNorm reduction dimensions and original chunks are unchanged.
"""

from contextlib import contextmanager
from types import MethodType

import torch
import triton
import triton.language as tl
from comfy.ldm.modules.diffusionmodules import model as dm
from triton.language.extra import libdevice

from . import require
from .jit import run_jit
from .reorder import transpose


@triton.jit
def _pack(
    X,
    Y,
    N,
    T,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    UP: tl.constexpr,
    FIRST: tl.constexpr,
    SILU: tl.constexpr,
    BP: tl.constexpr,
    BC: tl.constexpr,
):
    # Read coalesced x pixels of each input channel, transpose on chip,
    # and store a row of the packed convolution input.
    pixel = tl.program_id(0) * BP + tl.arange(0, BP)
    ch = tl.program_id(1) * BC + tl.arange(0, BC)
    div: tl.constexpr = 2 if UP else 1
    hp: tl.constexpr = H * div + 2
    wp: tl.constexpr = W * div + 2
    xx = tl.maximum(0, tl.minimum(W * div - 1, pixel % wp - 1)) // div
    yy = tl.maximum(0, tl.minimum(H * div - 1, (pixel // wp) % hp - 1)) // div
    ft = pixel // (hp * wp)
    if FIRST:
        ft = tl.maximum(0, ft - 2)
        if UP:
            ft = (ft + 1) // 2
    elif UP:
        ft = ft // 2
    src = (ft * H + yy) * W + xx
    v = tl.load(X + ch[:, None] * (T * H * W) + src[None, :], pixel[None, :] < N, other=0.0)
    if SILU:
        f = v.to(tl.float32)
        v = tl.div_rn(f, 1.0 + libdevice.exp(-f)).to(tl.bfloat16)
    tl.store(Y + pixel[:, None] * C + ch[None, :], tl.trans(v), pixel[:, None] < N)


def carry(ref, op, cin, cout, up=False, silu=False, skip=None):
    src = ref.pop()
    require(src.is_contiguous() and src.dtype == torch.bfloat16)
    b, c, t, h, w = src.shape
    require(b == 1 and c % 32 == 0)
    first = cin is None
    s = 2 if up else 1
    nt = t * s - int(up and first)
    hp, wp = h * s + 2, w * s + 2
    require((nt + 2) * hp * wp * c < 2**31)
    data = src.new_empty((nt + 2, hp, wp, c))
    out = data if first else data[2:]
    if not first:
        prev = cin.pop(0)
        data[:2].copy_(prev)
        del prev
    n = out.numel() // c
    run_jit(
        _pack,
        (triton.cdiv(n, 64), c // 32),
        src,
        out,
        n,
        t,
        h,
        w,
        c,
        up,
        first,
        silu,
        64,
        32,
        enable_fp_fusion=False,
        num_warps=4,
    )
    del src, out
    if cout is not None:
        cout.append(data[-2:].clone())
    x = data.unsqueeze(0).movedim(-1, 1)
    y = op(x)
    del x, data
    return transpose(y, False, skip)


def block(m, x, temb=None, conv_carry_in=None, conv_carry_out=None):
    require(temb is None and not m.training and not m.use_conv_shortcut)
    a, b = conv_carry_in, conv_carry_out
    h = carry([m.norm1(x)], m.conv1, a, b, silu=True)
    h = m.norm2(h)
    h = [h]
    if m.in_channels != m.out_channels:
        x = m.nin_shortcut(x)
    return carry(h, m.conv2, a, b, silu=True, skip=x)


@contextmanager
def apply(v, task, mode):
    net = getattr(v.first_stage_model, task + "r")
    require(net.carried and not net.fused_norm)
    changes = []

    def patch(obj, fn):
        require("forward" not in vars(obj))
        obj.forward = MethodType(fn, obj)
        changes.append(obj)

    try:
        if task == "decode":
            stages = net.up[:2]
            for i in (1, 2):
                op = net.up[i].upsample
                require(op.scale_factor == 2.0)
                patch(
                    op,
                    lambda m, x, conv_carry_in=None, conv_carry_out=None: carry(
                        [x], m.conv, conv_carry_in, conv_carry_out, up=True
                    ),
                )
        else:
            stages = net.down[:2]
            for stage in stages:
                patch(
                    stage.downsample,
                    lambda m, x, conv_carry_in=None, conv_carry_out=None: carry(
                        [x], m.conv, conv_carry_in, conv_carry_out
                    ),
                )
        for stage in stages:
            for layer in stage.block:
                require(
                    isinstance(layer, dm.ResnetBlock) and isinstance(layer.conv1, dm.CarriedConv3d)
                )
                patch(layer, lambda m, *args, **kw: block(m, *args, **kw))
        yield
    finally:
        for obj in changes:
            del obj.forward
