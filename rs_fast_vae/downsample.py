"""Remove a full-frame zero border when the stride-two consumer can supply it."""

from contextvars import ContextVar
from functools import wraps

import torch
from torch import nn
from torch.nn import functional as F

from . import plan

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
                {2: 0, 13: 0, 14: 3, 18: 0, 23: 0},
                {2: 0, 13: 1, 14: 2, 18: 0, 23: 0},
                {2: 3, 13: 0, 14: 2, 18: 0, 23: 2},
                {2: 0, 13: 0, 14: 3, 18: 0, 23: 2},
            )
            or engine == 45
            and knobs == {2: 0, 5: 3, 14: 2}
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
        or torch.__version__ != "2.14.0+cu130"
        or torch.cuda.current_device() != x.device.index
        or torch.cuda.is_current_stream_capturing()
        or torch.is_autocast_enabled("cuda")
        or not torch.backends.cudnn.enabled
        or torch.backends.cudnn.version() != 92400
        or torch.backends.cudnn.benchmark
        or torch.backends.cudnn.deterministic
        or torch.are_deterministic_algorithms_enabled()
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
