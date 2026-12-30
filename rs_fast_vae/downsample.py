"""Remove a full-frame zero border when the stride-two consumer can supply it."""

from contextvars import ContextVar
from functools import wraps

import torch
from torch import nn
from torch.nn import functional as F

from . import compat, plan
from .cudnn import Knob

_request = ContextVar("rs_implicit_pad", default=None)


def pair(layers):
    if len(layers) != 2:
        return False
    pad, conv = layers
    return (
        type(pad) is nn.ZeroPad2d
        and pad.padding == (0, 1, 0, 1)
        and pad.value == 0
        and "forward" not in vars(pad)
        and isinstance(conv, nn.Conv2d)
        and type(conv)._conv_forward is nn.Conv2d._conv_forward
        and getattr(type(conv).forward, "__module__", None) == "comfy.ops"
        and hasattr(getattr(type(conv), "forward_comfy_cast_weights", None), "_rs_direct_mm")
        and not {"forward", "forward_comfy_cast_weights", "_conv_forward"}.intersection(vars(conv))
        and conv.comfy_cast_weights
        and not conv.transposed
        and conv.groups == 1
        and conv.stride == (2, 2)
        and conv.kernel_size == (3, 3)
        and conv.dilation == (1, 1)
        and conv.padding == (0, 0)
        and conv.padding_mode == "zeros"
        and conv.in_channels == conv.out_channels
        and conv.in_channels % 32 == 0
        and conv.bias is not None
    )


def compatible(q, h, w, c):
    if q is None:
        return False
    try:
        native = q.read(h, w, c, c, 2)
        engine, knobs = native
        return (
            engine == 22
            and knobs
            in (
                plan.tile_knobs(0, 0, 3),
                plan.tile_knobs(0, 1, 2),
                plan.tile_knobs(3, 0, 2, spec=2),
                plan.tile_knobs(0, 0, 3, spec=2),
            )
            or engine == 45
            and knobs == {Knob.TILE_SIZE: 0, Knob.KBLOCK: 3, Knob.STAGES: 2}
        ) and native == q.read(h, w, c, c, 2, implicit=True)
    except (AttributeError, OSError, RuntimeError, ValueError, TypeError):
        return False


def ready(x, conv):
    if (
        type(x) is not torch.Tensor
        or x.ndim != 4
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.is_neg()
        or x.shape[:2] != (1, conv.in_channels)
        or x.numel() < 2**25
        or x.numel() >= 2**30
        or x.data_ptr() % 32
        or torch.version.hip
        or not compat.supports_conv()
        or not compat.current_stream_supported(x.device)
        or torch.is_autocast_enabled("cuda")
    ):
        return False
    h, w = x.shape[-2:]
    if h % 2 or w % 2 or min(h, w) < 32:
        return False
    with plan.convolution_scope() as q:
        return compatible(q, h, w, x.size(1))


def bind(original, layers, active, plain):
    pad, conv = layers

    @wraps(original)
    def forward(self, input):
        if (
            active(self) is None
            or tuple(self) != layers
            or not pair(layers)
            or not ready(input, conv)
            or not plain(conv, input)
        ):
            return original(self, input)
        # Still enter the Comfy convolution module for its cancellation check.
        token = _request.set((conv, input, pad))
        try:
            return conv(input)
        finally:
            _request.reset(token)

    return forward


def requested(layer, x):
    state = _request.get()
    return state[2] if state and state[0] is layer and state[1] is x else None


def apply(x, weight, bias):
    # output (i+1,j+1) starts at (2i,2j); the final tap sees the same zeros
    # as the explicit bottom/right pad. Restore the consumer's native layout.
    y = F.conv2d(x, weight, bias, stride=2, padding=2)
    return y[:, :, 1:, 1:].contiguous()
