"""Fuse the spatial shuffle shortcut with the last upsampling strip store.

Only replace a complete single-frame expression. Keep the native convolution
extent including both halo rows, and consume the original residual tensor
without producing a second expanded image. No model/geometry lookup.
"""

import ast
import inspect
import textwrap
from contextlib import nullcontext
from functools import wraps

import torch
from torch import nn

from . import bias, mode, plan, rearrange, strips

# ComfyUI expression templates (GPL-3.0). Match the whole outer body and
# every active statement of the inner block in the no-cache case.
_PARENT = ast.parse("""
def forward(self, x, feat_cache=None, feat_idx=[0], first_chunk=False):
    x_main = x
    for module in self.upsamples:
        x_main = module(x_main, feat_cache, feat_idx)
    if self.avg_shortcut is not None:
        if feat_cache is None:
            return strip_apply(lambda s: self.avg_shortcut(s, first_chunk), x, scale=self.avg_shortcut.factor_s, halo=0, out=x_main)
        x_shortcut = self.avg_shortcut(x, first_chunk)
        return x_main + x_shortcut
    else:
        return x_main
""").body[0]
_CHILD = ast.parse("""
def forward(self, x, feat_cache=None, feat_idx=[0]):
    b, c, t, h, w = x.size()
    t = x.shape[2]
    x = rearrange(x, "b c t h w -> (b t) c h w")
    if feat_cache is None and self.mode in ("upsample2d", "upsample3d"):
        x = strip_apply(self.resample, x, scale=2)
    else:
        x = self.resample(x)
    x = rearrange(x, "(b t) c h w -> b c t h w", t=t)
    return x
""").body[0]


def _matches(fn, template):
    if not inspect.isfunction(fn) or hasattr(fn, "__wrapped__") or fn.__code__.co_freevars:
        return False
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
    if template is _CHILD:
        if len(tree.body) != 8:
            return False
        for index, name in ((6, "downsample3d"), (1, "upsample3d")):
            branch = tree.body.pop(index)
            if not isinstance(branch, ast.If) or branch.orelse or len(branch.body) != 1:
                return False
            inner = branch.body[0]
            if not isinstance(inner, ast.If) or inner.orelse:
                return False
            if ast.dump(branch.test) != ast.dump(
                ast.parse(f'self.mode == "{name}"', mode="eval").body
            ):
                return False
            if ast.dump(inner.test) != ast.dump(
                ast.parse("feat_cache is not None", mode="eval").body
            ):
                return False
    return ast.dump(tree) == ast.dump(template)


def match(parent, child, shortcut):
    try:
        if not _matches(parent, _PARENT) or not _matches(child, _CHILD):
            return None
        if parent.__defaults__ != (None, [0], False) or child.__defaults__ != (None, [0]):
            return None
        host = strips.match_upsample(child)
        if not host or parent.__globals__.get("strip_apply") is not host:
            return None
        from einops import rearrange as rearrange_fn

        if child.__globals__.get("rearrange") is not rearrange_fn:
            return None
        if (
            not rearrange.match(shortcut, None)
            or "repeat_interleave" not in shortcut.__code__.co_names
        ):
            return None
        return host
    except (ImportError, SyntaxError, TypeError, ValueError, AttributeError, OSError, IndexError):
        return None


def _skip_view(x, channels, temporal, copies):
    # ic = (((oc + 1)*temporal - 1)*4 + dy*2 + dx) // copies
    # Each accepted mapping is a strided view, including channel-halving.
    b, c, h, w = x.shape
    if c * copies != channels * temporal * 4:
        return None
    if copies == 4 * temporal:
        return x.view(b, channels, h, 1, w, 1)
    if copies == 4:
        return x[:, temporal - 1 :: temporal].view(b, channels, h, 1, w, 1)
    if copies == 2:
        return x.view(b, channels, temporal, 2, h, w)[:, :, -1].transpose(2, 3).unsqueeze(-1)
    if copies == 1:
        return x.view(b, channels, temporal, 2, 2, h, w)[:, :, -1].permute(0, 1, 4, 2, 5, 3)
    return None


def _valid(seq, sc, x, first):
    if (
        type(x) is not torch.Tensor
        or x.ndim != 5
        or x.shape[0] != 1
        or x.shape[2] != 1
        or not x.numel()
        or not x.is_contiguous()
        or x.is_neg()
        or not x.is_floating_point()
        or x.device.type in ("mps", "meta")
        or torch.is_autocast_enabled(x.device.type)
        or type(first) is not bool
        or not all(
            type(vars(sc).get(k)) is int and vars(sc)[k] > 0
            for k in ("repeats", "factor_t", "factor_s", "out_channels")
        )
        or sc.factor_s != 2
        or (not first and sc.factor_t != 1)
        or type(seq) is not nn.Sequential
        or len(seq) != 2
        or any("forward" in vars(z) for z in (seq, seq[0], seq[1]))
        or type(seq[0]) is not nn.Upsample
        or seq[0].mode != "nearest-exact"
        or seq[0].size is not None
        or seq[0].scale_factor != (2.0, 2.0)
        or seq[0].recompute_scale_factor
        or seq[0].align_corners is not None
        or not isinstance(seq[1], nn.Conv2d)
        or "_conv_forward" in vars(seq[1])
        or type(seq[1])._conv_forward is not nn.Conv2d._conv_forward
        or (type(seq[1]) is not nn.Conv2d and type(seq[1]).forward.__module__ != "comfy.ops")
    ):
        return False
    conv = seq[1]
    return (
        conv.in_channels == conv.out_channels == sc.out_channels
        and conv.groups == 1
        and conv.kernel_size == (3, 3)
        and conv.padding == conv.stride == conv.dilation == (1, 1)
        and conv.padding_mode == "zeros"
        and not conv.transposed
        and not getattr(conv, "weight_function", None)
        and not getattr(conv, "bias_function", None)
        and "forward_comfy_cast_weights" not in vars(conv)
    )


def _upsample(source, x, skip, sc, seq, budget, stats, consume=None):
    c, h, w = source.shape[1:]
    count = -(-source.numel() * 4 // budget)
    step = -(-h // count)
    backend = None
    if source.is_cuda and mode() != "portable" and not torch.version.hip:
        from . import norm

        backend = norm if norm.can_expand(source, x, sc) else None
    query = plan.convolution_scope() if backend else nullcontext()
    with strips._block({id(seq[1])}), query as q:

        def fill(start, end, target):
            lo = max(0, start - 1)
            patch = source[:, :, lo : min(h, end + 1)]
            fast = backend and plan.same_spatial_plan(q, patch.size(-2), w, c)
            direct = None
            if (
                fast
                and c in (288, 576)
                and q.orders.get(("spatial", patch.size(-2), w, c))
                == (22, {2: 0, 13: 1, 14: 2, 18: 0, 23: 0})
            ):
                from . import operators

                direct = operators.direct_expand(seq[1], patch)
            y = backend.expand2(patch) if fast and direct is None else None
            b = None
            if direct is not None:
                y, b = direct
                del direct
                stats["implicit_expand"] += 1
            elif y is None:
                y = seq(patch)
            else:
                y, b = bias.call(seq[1], y)
                stats["expand_layout"] += 1
            rows = (start - lo) * 2
            y = y[:, :, rows : rows + 2 * (end - start)]
            if backend and backend.store2(y, x[:, :, start:end], target, sc, b):
                if b is not None:
                    stats["shuffle_bias"] += 1
                stats["shuffle_store"] += 1
            else:
                bias.restore(y, b)
                shape = (1, c, end - start, 2, w, 2)
                torch.add(y.view(shape), skip[:, :, start:end], out=target.view(shape))
                stats["shuffle_out"] += 1
            del y, target

        if consume is not None:
            return consume(fill, step, source, x)
        out = source.new_empty(1, c, 2 * h, 2 * w)
        for start in range(0, h, step):
            end = min(h, start + step)
            fill(start, end, out[:, :, 2 * start : 2 * end])
    return out.unsqueeze(2)


def bind(layer, active, forms):
    modules = layer._modules.get("upsamples")
    sc = layer._modules.get("avg_shortcut")
    if type(modules) is not nn.Sequential or sc is None or not len(modules):
        return None
    child = modules[-1]
    key = (type(layer).forward, type(child).forward, type(sc).forward)
    if key not in forms:
        forms[key] = match(*key)
    host = forms[key]
    if not host:
        return None
    parent = key[0]

    def execute(self, x, feat_cache, feat_idx, first_chunk, consume):
        stats = active(self, pattern=True)
        budget = host.__globals__.get("STRIP_ELEMS")
        seq = child._modules.get("resample")
        if (
            stats is None
            or feat_cache is not None
            or type(budget) is not int
            or budget <= 0
            or any(fn.__globals__.get("strip_apply") is not host for fn in key[:2])
            or self.upsamples is not modules
            or modules[-1] is not child
            or self.avg_shortcut is not sc
            or vars(child).get("mode") not in ("upsample2d", "upsample3d")
            or not _valid(seq, sc, x, first_chunk)
        ):
            return parent(self, x, feat_cache, feat_idx, first_chunk)
        raw = x.squeeze(2)
        skip = _skip_view(raw, sc.out_channels, sc.factor_t, sc.repeats)
        if skip is None or raw.size(2) * raw.size(3) * 4 * sc.out_channels <= budget:
            return parent(self, x, feat_cache, feat_idx, first_chunk)
        main = x
        for module in tuple(modules)[:-1]:
            main = module(main, feat_cache, feat_idx)
        if (
            type(main) is not torch.Tensor
            or main.shape != (1, sc.out_channels, 1, *x.shape[-2:])
            or main.dtype != x.dtype
            or main.device != x.device
            or not main.is_contiguous()
            or main.is_neg()
        ):
            main = child(main, feat_cache, feat_idx)
            return host(lambda s: sc(s, first_chunk), x, scale=2, halo=0, out=main)
        return _upsample(main.squeeze(2), raw, skip, sc, seq, budget, stats, consume)

    @wraps(parent)
    def run(self, x, feat_cache=None, feat_idx=parent.__defaults__[1], first_chunk=False):
        return execute(self, x, feat_cache, feat_idx, first_chunk, None)

    run._rs_fill = execute, host, sc

    return run
