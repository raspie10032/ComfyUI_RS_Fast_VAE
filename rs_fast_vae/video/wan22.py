"""Wan 2.2 48-channel VAE. Single-batch, 4n+1 BF16 video benchmark."""

from contextlib import contextmanager
from types import MethodType

import comfy.ops
import torch
import triton
import triton.language as tl
from comfy.ldm.wan import vae2_2 as wan

from ..wan.fast_ops import _norm_act
from . import require
from .jit import run_jit
from .reorder import transpose

fmt = torch.channels_last_3d


def to_last(x):
    if x.is_contiguous(memory_format=fmt):
        return x
    if x.is_contiguous():
        return transpose(x, True)
    # Frames returned by the 2D resampler are already T,C,H,W.
    if x.transpose(1, 2).is_contiguous():
        return (
            x.transpose(1, 2)
            .squeeze(0)
            .flatten(2)
            .transpose(1, 2)
            .contiguous()
            .view(x.size(2), x.size(3), x.size(4), x.size(1))
            .unsqueeze(0)
            .movedim(-1, 1)
        )
    return x.contiguous(memory_format=fmt)


def history(x, layer, cache, idx, bias=None):
    # Normalization writes straight into the causal convolution's NDHWC input.
    x = to_last(x)
    _, c, t, h, w = x.shape
    prev, cache[idx] = cache[idx], None
    first = prev is None
    require((t == 1 if first else t in (1, 2, 4)))
    data = torch.empty(
        (1, c, t if first else t + 2, h, w), memory_format=fmt, dtype=x.dtype, device=x.device
    )
    if not first:
        if prev.size(2) == 1:
            data[:, :, :1].zero_()
        data[:, :, 2 - prev.size(2) : 2].copy_(prev)
        del prev
    out = data[:, :, -t:]
    n = h * w * t
    require(
        0 < n * c < 2**31
        and layer.gamma.is_contiguous()
        and layer.gamma.numel() == c
        and layer.gamma.device == x.device
        and layer.gamma.dtype == x.dtype == torch.bfloat16
    )
    require(
        bias is None
        or (
            bias.device == x.device
            and bias.dtype == x.dtype
            and bias.numel() == c
            and bias.is_contiguous()
        )
    )
    require(c % 16 == 0 and n % 4 == 0 and layer.bias is None)
    run_jit(
        _norm_act,
        (triton.cdiv(n, 16),),
        x,
        layer.gamma,
        bias,
        out,
        layer.scale,
        n,
        n % 16 != 0,
        c,
        16,
        True,
        16,
        num_warps=4,
        enable_fp_fusion=False,
    )
    cache[idx] = data if first else data[:, :, -2:].clone()
    return data, first


def residual(block, x, cache, idx):
    r = block.residual
    j = idx[0]
    old = x
    x, first = history(x, r[0], cache, j)
    comfy.ops.run_every_op()
    with comfy.ops.CastBiasWeightContext(r[2], x, offloadable=True) as (w, b):
        x = r[2]._conv_forward(x, w, None, autopad="causal_zero" if first else None)
        x, first = history(x, r[3], cache, j + 1, b)
    idx[0] += 2
    x = wan.ops.Conv3d.forward(r[6], x, autopad="causal_zero" if first else None)
    return x.add_(block.shortcut(old))


@triton.jit
def _add_repeat(X, Y, N, H, W, C: tl.constexpr, IN: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    p = i // C
    c = i % C
    row = p // W
    # Spatial 2x upsampling. A 2:1 channel reduction puts the channel
    # pair on alternate rows (r before s in DupUp3D).
    src = ((row // 2) * (W // 2) + (p % W) // 2) * IN + c * (IN // C) + (row % 2) * (IN // C - 1)
    x = tl.load(X + src, i < N, other=0.0).to(tl.float32)
    y = tl.load(Y + i, i < N, other=0.0).to(tl.float32)
    tl.store(Y + i, y + x, i < N)


def up(layer, x, cache, idx, first, mode):
    y = x
    for module in layer.upsamples:
        if isinstance(module, wan.Resample):
            y = to_last(y)
        y = module(y, cache, idx)
    skip = layer.avg_shortcut
    if skip is not None:
        require(
            x.shape[2] == y.shape[2]
            and x.shape[3] * 2 == y.shape[3]
            and x.shape[4] * 2 == y.shape[4]
            and skip.factor_t == 1
            and skip.factor_s == 2
            and x.size(1) == 2 * y.size(1)
        )
        x = to_last(x)
        y = to_last(y)
        n = y.numel()
        require(n < 2**31)
        run_jit(
            _add_repeat,
            (triton.cdiv(n, 512),),
            x,
            y,
            n,
            y.size(3),
            y.size(4),
            y.size(1),
            x.size(1),
            512,
        )
    return y


def head(net, x, cache, idx):
    x, first = history(x, net.head[0], cache, idx[0])
    idx[0] += 1
    return wan.ops.Conv3d.forward(
        net.head[2], transpose(x, False), autopad="causal_zero" if first else None
    )


def decode(m, z, mode):
    net = m.decoder
    x = m.conv2(z)
    cache = [None] * wan.count_conv3d(net)
    parts = []
    for i, frame in enumerate(x.split(1, dim=2)):
        idx = [0]
        h = net(frame, cache, idx, i == 0)
        if mode == "half":
            # Temporal upsampling is complete at this point.
            pieces = [
                finish(net, chunk, cache, idx.copy(), i == 0, mode) for chunk in h.split(2, dim=2)
            ]
            parts.append(torch.cat(pieces, 2))
            del pieces
        else:
            parts.append(finish(net, h, cache, idx, i == 0, mode))
        del h
    del cache
    return wan.unpatchify(torch.cat(parts, 2), m.patch_size)


def finish(net, h, cache, idx, first, mode):
    h = up(net.upsamples[2], h, cache, idx, first, mode)
    for layer in net.upsamples[3].upsamples:
        h = layer(h, cache, idx)
    return head(net, h, cache, idx)


def prefix(net, x, cache, idx, first):
    p = cache[0]
    cache[0] = x if p is None else torch.cat((p[:, :, -1:], x), dim=2)
    x = net.conv1(x, p)
    idx[0] = 1
    for layer in net.middle:
        x = layer(x, cache, idx) if isinstance(layer, wan.ResidualBlock) else layer(x)
    for i in (0, 1):
        x = net.upsamples[i](x, cache, idx, first)
    return x


def encode(m, x, mode):
    net = m.encoder
    x = wan.patchify(x, m.patch_size)
    cache = [None] * wan.count_conv3d(net)
    out = []
    for part in (x[:, :, :1], *x[:, :, 1:].split(4, dim=2)):
        out.append(net(part, cache, [0]))
    return m.conv1(torch.cat(out, 2)).chunk(2, dim=1)[0]


@contextmanager
def apply(v, task, mode):
    m = v.first_stage_model
    require(type(m) is wan.WanVAE and m.patch_size == 2)
    changes = []

    def patch(obj, fn, name="forward"):
        require(name not in vars(obj))
        setattr(obj, name, MethodType(fn, obj))
        changes.append((obj, name))

    try:
        if task == "encode":
            stages = m.encoder.downsamples[:2]
            for stage in stages:
                patch(
                    stage.downsamples[-1],
                    lambda op, x, *a, **kw: wan.Resample.forward(op, transpose(x, False), *a, **kw),
                )
        else:
            stages = m.decoder.upsamples[3:]
            if mode in ("middle", "half"):
                for block in m.decoder.upsamples[2].upsamples[1:3]:
                    patch(block, residual)
            patch(m.decoder, prefix)
        for stage in stages:
            for layer in stage.modules():
                if isinstance(layer, wan.ResidualBlock):
                    patch(layer, residual)
        fn = encode if task == "encode" else decode
        patch(m, lambda m, x: fn(m, x, mode), task)
        yield
    finally:
        for obj, name in reversed(changes):
            delattr(obj, name)
