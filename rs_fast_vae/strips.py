"""Fuse storage of the interior rows of a strip and a residual addition.

The matcher looks for the operation, not the model containing it. The halo
width, strip budget, and operations on the halo must remain the host's own.
"""

import ast
import inspect
import textwrap
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import torch
from torch import nn

from . import bias, chain, norm, providers

# Weight lifetime is one recognized, hook-free strip_apply expression.
projecting = ContextVar("rs_residual_project", default=None)
pending = ContextVar("rs_vae_strip_weights", default=None)


@contextmanager
def _block(members):
    """One non-reentrant strip loop. Drop references even if an exception
    traceback or a copied execution context outlives the loop.
    """
    copies = {}
    token = pending.set((members, copies))
    try:
        yield
    finally:
        pending.reset(token)
        copies.clear()
        members.clear()


_ARM = ast.parse("""
if feat_cache is None:
    return strip_apply(lambda s: self.residual(s).add_(self.shortcut(s)), x, halo=2)
""").body[0]


def match(fn):
    try:
        params = inspect.signature(fn, follow_wrapped=False).parameters
        if (
            tuple(params) != ("self", "x", "feat_cache", "feat_idx")
            or any(a.kind != a.POSITIONAL_OR_KEYWORD for a in params.values())
            or params["feat_cache"].default is not None
            or params["feat_idx"].default != [0]
            or fn.__code__.co_freevars
            or hasattr(fn, "__wrapped__")
        ):
            return None
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
        if tree.decorator_list or ast.dump(tree.body[0]) != ast.dump(_ARM):
            return None
        strip = fn.__globals__["strip_apply"]
        tree = ast.parse(textwrap.dedent(inspect.getsource(strip))).body[0]
        if tree.decorator_list or hasattr(strip, "__wrapped__") or not inspect.isfunction(strip):
            return None
        if (
            ast.dump(tree.args) != ast.dump(_ARGS)
            or ast.dump(ast.Module(body=tree.body, type_ignores=[])) != _BODY
        ):
            return None
        return strip
    except (KeyError, AttributeError, IndexError, SyntaxError, TypeError, ValueError, OSError):
        return None


def eligible(layer, parts, rules):
    # Only a new spatial convolution result with one consumer may be donated.
    if not parts or len(parts) != 2:
        return False
    if not all(
        isinstance(m, nn.Conv3d)
        and m.kernel_size[-2:] == (3, 3)
        and m.padding == (0, 1, 1)
        and (m.kernel_size[0] == 1 or type(m) is not nn.Conv3d)
        for *_, m in parts
    ):
        return False
    a, b = parts[0][-1], parts[1][-1]
    sc = layer.shortcut
    return a.out_channels == b.in_channels == b.out_channels and (
        (type(sc) is nn.Identity and a.in_channels == b.out_channels)
        or (
            isinstance(sc, nn.Conv3d)
            and chain._spatial_conv(sc, rules)
            and sc.kernel_size == (1, 1, 1)
            and not any(sc.padding)
            and sc.in_channels == a.in_channels
            and sc.out_channels == b.out_channels
        )
    )


def residual(original, strip, active):
    @wraps(original)
    def run(self, x, *args, **kwargs):
        stats = active(self, pattern=True)
        if (
            stats is None
            or len(args) > 2
            or set(kwargs) - {"feat_cache", "feat_idx"}
            or (args and "feat_cache" in kwargs)
            or (len(args) == 2 and "feat_idx" in kwargs)
            or (args[0] if args else kwargs.get("feat_cache")) is not None
            or original.__globals__.get("strip_apply") is not strip
            or type(x) is not torch.Tensor
            or x.ndim != 5
            or x.shape[0] != 1
            or x.shape[2] != 1
            or not x.numel()
            or x.stride(1) == 1
            or not x.is_contiguous()
            or x.layout != torch.strided
            or x.is_neg()
            or not x.is_floating_point()
            or x.device.type in ("mps", "meta")
            or torch.is_autocast_enabled(x.device.type)
        ):
            return original(self, x, *args, **kwargs)
        budget = strip.__globals__.get("STRIP_ELEMS")
        if type(budget) is not int or budget <= 0:
            return original(self, x, *args, **kwargs)
        if x.numel() <= budget and not (
            type(self.shortcut) is nn.Identity
            and x.size(1) >= 1024
            and x.dtype == torch.bfloat16
            and x.is_cuda
            and norm._supports(x.device, x.dtype)
        ):
            return original(self, x, *args, **kwargs)
        count = -(-x.numel() // budget)
        height = x.size(-2)
        step = -(-height // count)
        dest = None
        members = {id(m) for m in self.residual if isinstance(m, nn.Conv3d)}
        members.add(id(self.shortcut))
        sink = [self.residual, None]
        token = chain.deferred.set(sink)
        try:
            with _block(members):
                for start in range(0, height, step):
                    end = min(height, start + step)
                    first = max(0, start - 2)
                    patch = x.narrow(-2, first, min(height, end + 2) - first)
                    y = self.residual(patch).narrow(-2, start - first, end - start)
                    b = sink[1]
                    sink[1] = None
                    if dest is None:
                        dest = y.new_empty(*y.shape[:-2], height, y.size(-1))
                    target = dest.narrow(-2, start, end - start)
                    _store(self, patch, y, b, target, start - first, stats)
                    del y, target
                return dest
        finally:
            chain.deferred.reset(token)
            sink.clear()

    return run


# ComfyUI strip_apply signature and body (GPL-3.0), normalized for matching.
_FUNC = ast.parse("""
def strip_apply(fn, x, scale=1, halo=1, out=None):
    n = -(-x.numel() * scale * scale // STRIP_ELEMS)
    if n <= 1 and out is None:
        return fn(x)
    add = out is not None
    size = x.shape[-2]
    step = -(-size // n)
    for a in range(0, size, step):
        b = min(size, a + step)
        lo = max(0, a - halo)
        y = fn(x.narrow(-2, lo, min(size, b + halo) - lo)).narrow(-2, (a - lo) * scale, (b - a) * scale)
        if comfy.model_management.is_device_mps(x.device):
            comfy.model_management.synchronize()
        if out is None:
            out = y.new_empty(*y.shape[:-2], size * scale, y.shape[-1])
        dst = out.narrow(-2, a * scale, (b - a) * scale)
        if add:
            dst.add_(y)
        else:
            dst.copy_(y)
    return out
""").body[0]
_ARGS = _FUNC.args
_BODY = ast.dump(ast.Module(body=_FUNC.body, type_ignores=[]))


def match_upsample(fn):
    """Recognize a single call to strip_apply over a two-op sequence.

    Leave all branching, reshaping, boundaries and tiling in the host code.
    Only the weight of the inner convolution can live across the strips.
    """
    try:
        code = fn.__code__
        if (
            hasattr(fn, "__wrapped__")
            or code.co_freevars
            or tuple(inspect.signature(fn).parameters) != ("self", "x", "feat_cache", "feat_idx")
            or fn.__defaults__ != (None, [0])
        ):
            return False
        host = fn.__globals__["strip_apply"]
        tree = ast.parse(textwrap.dedent(inspect.getsource(host))).body[0]
        if (
            not inspect.isfunction(host)
            or tree.decorator_list
            or hasattr(host, "__wrapped__")
            or ast.dump(tree.args) != ast.dump(_ARGS)
            or ast.dump(ast.Module(body=tree.body, type_ignores=[])) != _BODY
        ):
            return False
        arm = ast.parse("strip_apply(self.resample, x, scale=2)").body[0].value
        method = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
        if method.decorator_list or not isinstance(method, ast.FunctionDef):
            return None
        # Reject a second use of the same projection outside the native
        # two-arm resampling expression. Inference parameters have no version.
        visits = [
            n for n in ast.walk(method) if isinstance(n, ast.Attribute) and n.attr == "resample"
        ]
        if len(visits) != 2:
            return None
        branch = ast.parse("""
if feat_cache is None and self.mode in ("upsample2d", "upsample3d"):
    x = strip_apply(self.resample, x, scale=2)
else:
    x = self.resample(x)
""").body[0]
        if not any(
            ast.dump(item) == ast.dump(branch) for item in method.body if isinstance(item, ast.If)
        ):
            return None
        uses = [
            v
            for v in ast.walk(method)
            if isinstance(v, ast.Call)
            and isinstance(v.func, ast.Name)
            and v.func.id == "strip_apply"
        ]
        return host if len(uses) == 1 and ast.dump(uses[0]) == ast.dump(arm) else None
    except (AttributeError, TypeError, SyntaxError, IndexError, KeyError, ValueError, OSError):
        return None


def upsample(original, host, active):
    @wraps(original)
    def run(self, x, *args, **kwargs):
        seq = self._modules.get("resample")
        if (
            active(self, pattern=True) is None
            or type(x) is not torch.Tensor
            or not x.is_cuda
            or x.ndim != 5
            or x.size(0) != 1
            or x.size(2) != 1
            or original.__globals__.get("strip_apply") is not host
            or (args and args[0] is not None)
            or kwargs.get("feat_cache") is not None
            or type(seq) is not nn.Sequential
            or vars(self).get("mode") not in ("upsample2d", "upsample3d")
            or len(seq) != 2
            or "forward" in vars(seq)
            or type(seq[0]) is not nn.Upsample
            or "forward" in vars(seq[0])
            or seq[0].mode != "nearest-exact"
            or seq[0].scale_factor != (2.0, 2.0)
            or not isinstance(seq[1], nn.Conv2d)
            or "forward" in vars(seq[1])
            or "_conv_forward" in vars(seq[1])
            or getattr(type(seq[1]).forward, "__module__", None) != "comfy.ops"
            or type(seq[1])._conv_forward is not nn.Conv2d._conv_forward
        ):
            return original(self, x, *args, **kwargs)
        with _block({id(seq[1])}):
            return original(self, x, *args, **kwargs)

    return run


def _store(layer, patch, y, b, target, crop, stats):
    if b is not None and type(layer.shortcut) is not nn.Identity:
        ctx = projecting.set((layer.shortcut, y, b, target, crop))
        try:
            skip = layer.shortcut(patch)
        finally:
            projecting.reset(ctx)
        if skip is target:
            del y, skip, target
            return
    else:
        skip = layer.shortcut(patch)
    skip = skip.narrow(-2, crop, target.size(-2))
    if b is not None and norm.move_planes(y, skip, target, b):
        stats["bias_residual_store"] += 1
    elif providers.store_residual(bias.restore(y, b), skip, target):
        stats["residual_store"] += 1
    else:
        torch.add(y, skip, out=target)
        stats["residual_out"] += 1
    del y, skip, target
