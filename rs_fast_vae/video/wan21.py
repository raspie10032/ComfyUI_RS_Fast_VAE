"""Wan 2.1 clip-local residual history. All state is local to one encode or decode."""

from contextlib import contextmanager
from types import MethodType

import comfy.ops
import torch
import triton
import triton.language as tl
from comfy.ldm.wan import vae as wan

from .. import plan
from ..wan.aot import OnePass, launch, use_kernels
from ..wan.fast_ops import _norm_act
from ..wan.fast_ops import run as fused
from ..wan.stencil import spatial_conv
from . import require
from .jit import run_jit
from .stripes import decode_stripes, encode_stripes

fmt = torch.channels_last_3d


@triton.jit
def _merge(X, B, R, L, C: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = p < L
    x = tl.load(X + p, valid, other=0.0).to(tl.float32)
    b = tl.load(B + p % C).to(tl.float32)
    r = tl.load(R + p, valid, other=0.0).to(tl.float32)
    u = (x + b).to(tl.bfloat16).to(tl.float32)
    tl.store(X + p, u + r, valid)


def norm_to(x, layer, bias, out):
    n = x.numel() // x.size(1)
    require(n % 16 == 0 and x.size(1) in (96, 192) and x.shape == out.shape)
    require(x.is_contiguous(memory_format=fmt) and out.is_contiguous(memory_format=fmt))
    require(
        0 < x.numel() < 2**31
        and layer.gamma.is_contiguous()
        and layer.gamma.numel() == x.size(1)
        and layer.gamma.device == x.device
        and layer.gamma.dtype == x.dtype == torch.bfloat16
    )
    require(
        bias is None
        or (
            bias.device == x.device
            and bias.dtype == x.dtype
            and bias.numel() == x.size(1)
            and bias.is_contiguous()
        )
    )
    launch(_norm_act, (n // 16,))(
        x,
        layer.gamma,
        bias,
        out,
        layer.scale,
        n,
        False,
        x.size(1),
        16,
        True,
        16,
        enable_fp_fusion=False,
        num_warps=4,
    )


class History:
    """Each row of the queue has two older frames followed by the active frames.
    Traverse layers in descending address order. The old frames are consumed
    before the next layer reuses them. Mirror the first two slots at wraparound.
    """

    def __init__(self, count):
        self.count = count
        self.reset()

    def reset(self):
        self.cur = None
        self.buf = None
        self.pos = 0

    def push(self, x, layer, bias, first):
        _, c, t, h, w = x.shape
        require(1 <= t <= 4)
        if first:
            require(t == 1 and self.cur is None)
        else:
            require(self.cur is not None)
        if self.buf is None:
            self.buf = x.new_empty((self.count * 2 + 4, h, w, c))
        if first:
            start = 2 * (self.count - 1 - self.pos)
            self.buf[start].zero_()
            dest = self.buf[start + 1 : start + 2]
            out = dest.unsqueeze(0).movedim(-1, 1)
            norm_to(x, layer, bias, out)
            self.pos += 1
            if self.pos == self.count:
                self.pos = 0
                self.cur = 2 * (self.count - 1)
            return out
        size = 2 * self.count + t
        j = self.cur
        require(j + 2 + t <= self.buf.size(0))
        out = self.buf[j : j + 2 + t].unsqueeze(0).movedim(-1, 1)
        norm_to(x, layer, bias, out[:, :, 2:])
        if j + 2 + t > size:
            overflow = j + 2 + t - size
            self.buf[:overflow].copy_(self.buf[size : size + overflow])
        self.cur = (j - 2) % size
        return out


def history(x, cache, idx, final):
    prev = cache[idx]
    cache[idx] = None if final else x
    if prev is None:
        require(x.shape[2] == 1)
        return x, True
    seq = [prev.movedim(1, -1), x.movedim(1, -1)]
    if prev.shape[2] == 1:
        seq.insert(0, torch.zeros_like(seq[0]))
    return torch.cat(seq, dim=1).movedim(-1, 1), False


def norm_history(x, layer, bias, cache, idx, final, ring):
    first = cache[idx] is None
    x = x.contiguous(memory_format=fmt)
    if ring is not None:
        cache[idx] = True
        return ring.push(x, layer, bias, first), first
    x = fused(x, layer, bias=bias, nchw_reduction=True)
    return history(x, cache, idx, final)


def block(layer, x, feat_cache, feat_idx, final=False, *, rings, merge=True):
    old = x
    r = layer.residual
    idx = feat_idx[0]
    x, first = norm_history(x, r[0], None, feat_cache, idx, final, rings[0])
    comfy.ops.run_every_op()
    with comfy.ops.CastBiasWeightContext(r[2], x, offloadable=True) as (w, b):
        x = r[2]._conv_forward(x, w, None, autopad="causal_zero" if first else None)
        x, first = norm_history(x, r[3], b, feat_cache, idx + 1, final, rings[1])
    feat_idx[0] += 2
    if (
        not merge
        or not old.is_contiguous(memory_format=fmt)
        or not isinstance(layer.shortcut, torch.nn.Identity)
    ):
        x = r[6](x) if first else wan.ops.Conv3d.forward(r[6], x)
        x.add_(layer.shortcut(old))
        return x
    comfy.ops.run_every_op()
    with comfy.ops.CastBiasWeightContext(r[6], x, offloadable=True) as (w, b):
        x = r[6]._conv_forward(x, w, None, autopad="causal_zero" if first else None)
        require(x.is_contiguous(memory_format=fmt) and old.is_contiguous(memory_format=fmt))
        require(
            x.shape == old.shape
            and b is not None
            and b.numel() == x.size(1)
            and b.is_contiguous()
            and b.device == x.device == old.device
            and b.dtype == x.dtype == old.dtype == torch.bfloat16
        )
        run_jit(
            _merge,
            (triton.cdiv(x.numel(), 1024),),
            x,
            b,
            old,
            x.numel(),
            x.size(1),
            1024,
            enable_fp_fusion=False,
        )
    return x


def spatial(layer, x, stride, full_width):
    conv = layer[1]
    require(0 < x.size(-1) <= full_width)
    choice = plan.order(x, conv.out_channels, stride, full_width=full_width)
    # A native op on a stripe can select a different reduction than the full frame.
    # Unknown plans must release the private view and retry the entire clip.
    require(choice is not None and choice[1] == 1)
    group = choice[0]
    if group is None:
        return conv(layer[0](x.contiguous()))
    comfy.ops.run_every_op()
    with comfy.ops.CastBiasWeightContext(conv, x, offloadable=True) as (w, b):
        frames = [
            spatial_conv(
                f.contiguous(memory_format=torch.channels_last), w, b, stride=stride, group=group
            )
            for f in x.split(1)
        ]
    return torch.cat(frames, 0) if len(frames) > 1 else frames[0]


@contextmanager
def variant(v, mode, pixel_width):
    m = v.first_stage_model
    enc, dec = m.encoder, m.decoder
    changed = []

    def patch(obj, fn, name="forward"):
        require(name not in vars(obj))
        setattr(obj, name, MethodType(fn, obj))
        changed.append((obj, name))

    count = 2
    high_d = History(7)
    high_e = History(4)
    try:
        for layers, inds, high in (
            (dec.upsamples, [8, 9, 10, 12, 13, 14], high_d),
            (enc.downsamples, [0, 1, 3, 4], high_e),
        ):
            for i in inds:
                a = high if i in (0, 1, 12, 13, 14) else None
                rings = (None if i == 3 else a, a)

                def call(layer, *args, rings=rings, **kwargs):
                    return block(layer, *args, rings=rings, **kwargs)

                patch(layers[i], call)
        for i, width in ((2, pixel_width), (5, pixel_width // 2)):
            patch(enc.downsamples[i].resample, lambda op, x, w=width: spatial(op, x, 2, w))

        def tail(op, *args, **kwargs):
            result = wan.Resample.forward(op, *args, **kwargs)
            return None if result is None else result.contiguous()

        patch(enc.downsamples[5], tail)
        for i, width in ((7, pixel_width // 4), (11, pixel_width // 2)):
            patch(dec.upsamples[i].resample, lambda op, x, w=width: spatial(op, x, -2, w))

        def run_up(self, i, ref, cache, idx, chunks):
            if i == 7:
                chunks.append(ref[0])
                ref[0] = None
                return
            if i == len(self.upsamples):
                x, ref[0] = ref[0], None
                j = idx[0]
                x, first = norm_history(x, self.head[0], None, cache, j, False, high_d)
                layer = self.head[2]
                out = layer(x) if first else wan.ops.Conv3d.forward(layer, x)
                chunks.append(out)
                idx[0] += 1
                return
            return wan.Decoder3d.run_up(self, i, ref, cache, idx, chunks)

        patch(dec, run_up, "run_up")

        def reset():
            for hist in (high_d, high_e):
                hist.reset()

        if mode == "stream":
            from .streaming import decode_stream, encode_stream, output_shape

            m.comfy_has_chunked_io = True
            changed.append((m, "comfy_has_chunked_io"))
            patch(m, output_shape, "decode_output_shape")
            patch(
                m,
                lambda m, z, output_buffer: decode_stream(m, z, output_buffer, reset, count),
                "decode",
            )
            patch(m, lambda m, x, device: encode_stream(m, x, device, reset, count), "encode")
        else:
            patch(m, lambda m, z: decode_stripes(m, z, count, reset), "decode")
            patch(m, lambda m, x: encode_stripes(m, x, count, reset), "encode")
        kernels = OnePass(v.device)
        with use_kernels(kernels), plan.convolution_scope(kernels.context_id) as query:
            require(query is not None)
            yield
    finally:
        for obj, name in changed:
            delattr(obj, name)
