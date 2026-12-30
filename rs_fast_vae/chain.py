"""Local fusion for a sequence of channel norm, SiLU and spatial convolution.

No checkpoint, image geometry or vendor names participate in pattern matching.
The optional implementation only supplies the norm/SiLU tensor. Keep the
consumer's rank, autocast, parameter materialization and native convolution.
"""

import ast
import inspect
import textwrap
from contextvars import ContextVar
from functools import wraps

import torch
from torch import nn

from . import bias, mode, providers
from . import norm as kernels


def _spatial_conv(m, conv_rules):
    if (
        not isinstance(m, (nn.Conv2d, nn.Conv3d))
        or m.groups != 1
        or m.padding_mode != "zeros"
        or m.transposed
        or "forward" in vars(m)
        or "_conv_forward" in vars(m)
        or "forward_comfy_cast_weights" in vars(m)
        or getattr(m, "weight_function", None)
        or getattr(m, "bias_function", None)
        or type(m.weight) is not nn.Parameter
        or not m.weight.is_contiguous()
        or any(v != 1 for v in (*m.stride, *m.dilation))
    ):
        return False
    if type(m) in (nn.Conv2d, nn.Conv3d):
        return True
    cls = type(m)
    if cls not in conv_rules:
        conv_rules[cls] = isinstance(m, nn.Conv3d) and _single_frame(cls.forward)
    return conv_rules[cls]


def _single_frame(method):
    # Third party single-frame adapters that call their parent's convolution.
    # Match the live arm and the conditions leading up to it, not the class name.
    try:
        if hasattr(method, "__wrapped__"):
            return False
        body = ast.parse(textwrap.dedent(inspect.getsource(method))).body[0]
        if (
            body.decorator_list
            or list(inspect.signature(method).parameters)
            != ["self", "x", "cache_x", "cache_list", "cache_idx"]
            or method.__defaults__ != (None, None, None)
        ):
            return False
        want = ast.parse("""if cache_list is not None:
    cache_x = cache_list[cache_idx]
    cache_list[cache_idx] = None
if cache_x is None and x.shape[2] == 1:
    return super().forward(x, autopad="causal_zero")
""")
        return ast.dump(ast.Module(body=body.body[:2], type_ignores=[])) == ast.dump(want)
    except (TypeError, OSError, AttributeError, IndexError, SyntaxError, ValueError):
        return False


def plan(layers, rules, check, conv_rules):
    parts = []
    i = 0
    while i < len(layers):
        if i + 2 >= len(layers):
            return None
        norm, act = layers[i : i + 2]
        expression = rules.get(type(norm))
        if (
            not expression
            or not expression[0]
            or type(act) is not nn.SiLU
            or act.inplace
            or not check(
                type(act).forward, "torch.nn.modules.activation", ("self", "input"), ("silu",)
            )
        ):
            return None
        scale, gain = expression[1:]
        if (
            scale not in vars(norm)
            or gain not in norm._parameters
            or vars(norm).get("channel_first") is not True
            or getattr(norm, "bias", 1) is not None
            or type(getattr(norm, scale)) is not float
        ):
            return None
        i += 2
        if type(layers[i]) is nn.Dropout and not layers[i].training:
            i += 1
        if i >= len(layers) or not _spatial_conv(layers[i], conv_rules):
            return None
        conv = layers[i]
        parts.append((norm, act, scale, gain, conv))
        i += 1
    return tuple(parts)


def fused(orig, parts, active):
    @wraps(orig)
    def run(self, input):
        x = input
        stats = active(self, pattern=True)
        if (
            stats is None
            or mode() == "portable"
            or type(x) is not torch.Tensor
            or x.ndim < 2
            or x.size(0) != 1
            or not x.numel()
            or x.layout != torch.strided
            or x.ndim not in (4, 5)
            or not x.is_floating_point()
            or (x.ndim == 5 and x.size(2) != 1)
            or x.is_neg()
            or torch.is_autocast_enabled(x.device.type)
        ):
            return orig(self, input)
        fmt = torch.channels_last if x.ndim == 4 else torch.channels_last_3d
        # Native elementwise output chooses the dense input's logical layout.
        last = x.stride(1) == 1 and x.is_contiguous(memory_format=fmt)
        if not last and (not x[:, 0].is_contiguous() or x.stride(1) < x[0, 0].numel()):
            return orig(self, input)
        del input
        sink = deferred.get()
        defer = sink is not None and sink[0] is self
        pending = None
        for i, (norm, act, scale, gain, conv) in enumerate(parts):
            g = getattr(norm, gain)
            split_input = i == 0 and defer and len(sink) > 2 and sink[2]
            layout_changed = i > 0 and not last and x.is_contiguous(memory_format=fmt)
            out = None
            if (
                type(g) is nn.Parameter
                and tuple(g.shape) == (x.size(1),) + (1,) * (x.ndim - 2)
                and norm.channel_first is True
                and norm.bias is None
                and not g.is_neg()
                and len(conv.kernel_size) == x.ndim - 2
            ):
                if not layout_changed or x.stride(1) == 1:
                    if split_input:
                        out = kernels.split_activation(x, g, getattr(norm, scale))
                        stats["split_plane_act"] += 1
                    if out is None and not last and x.size(1) >= 1024 and not split_input:
                        out = kernels.bridge(x, g, getattr(norm, scale), layout_changed, pending)
                        if out is not None:
                            stats["wide_bridge"] += 1
                            if pending is not None:
                                stats["bias_norm_silu"] += 1
                            pending = None
                    if pending is not None and layout_changed:
                        out = kernels.biased_act(x, pending, g, getattr(norm, scale))
                        if out is not None:
                            stats["bias_norm_silu"] += 1
                            pending = None
                    if out is None:
                        bias.restore(x, pending)
                        pending = None
                        out = providers.normalize_silu(x, g, getattr(norm, scale), layout_changed)
            if out is None and split_input:
                raise kernels.SplitUnavailable
            if out is None:
                bias.restore(x, pending)
                pending = None
                if layout_changed:
                    x = x.contiguous()
                out = act(norm(x))
            else:
                stats["norm_silu"] += 1
            del x
            if (
                len(parts) == 2
                and out.is_cuda
                and (
                    (defer and (i == 1 or conv.out_channels <= 576))
                    or (not last and i == 0 and 1024 <= conv.out_channels <= 2048)
                )
            ):
                x, pending = bias.call(conv, out)
            else:
                x = conv(out)
            del out
        if defer:
            sink[1] = pending
        return x if last or defer else x.contiguous()

    return run


deferred = ContextVar("defer_last_copy", default=None)
