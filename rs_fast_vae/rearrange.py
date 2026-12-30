"""Recognize two tensor rearrangements, independent of the enclosing network.

The two expressions below follow the ordering of ComfyUI's single frame
resampling shortcuts (GPL-3.0). Keep the original callable on every other
expression, dynamic attribute, shape or calling convention.
"""

import ast
import inspect
import textwrap
from functools import wraps

import torch
import torch.nn.functional as F

from . import mode, providers


def _formula(source):
    return ast.dump(ast.parse(source))


_SHUFFLE = _formula("""
x = x.repeat_interleave(self.repeats, dim=1)
x = x.view(x.size(0), self.out_channels, self.factor_t, self.factor_s, self.factor_s, x.size(2), x.size(3), x.size(4))
x = x.permute(0,1,5,2,6,3,7,4).contiguous()
x = x.view(x.size(0), self.out_channels, x.size(2)*self.factor_t, x.size(4)*self.factor_s, x.size(6)*self.factor_s)
if first_chunk:
    x = x[:,:,self.factor_t-1:,:,:]
return x
""")
_MEAN = _formula("""
pad_t=(self.factor_t-x.shape[2]%self.factor_t)%self.factor_t
pad=(0,0,0,0,pad_t,0)
x=F.pad(x,pad)
B,C,T,H,W=x.shape
x=x.view(B,C,T//self.factor_t,self.factor_t,H//self.factor_s,self.factor_s,W//self.factor_s,self.factor_s)
x=x.permute(0,1,3,5,7,2,4,6).contiguous()
x=x.view(B,C*self.factor,T//self.factor_t,H//self.factor_s,W//self.factor_s)
x=x.view(B,self.out_channels,self.group_size,T//self.factor_t,H//self.factor_s,W//self.factor_s)
x=x.mean(dim=2)
return x
""")


def match(orig, active):
    try:
        body = ast.parse(textwrap.dedent(inspect.getsource(orig))).body[0]
        sig = inspect.signature(orig, follow_wrapped=False)
        if (
            body.decorator_list
            or orig.__code__.co_freevars
            or any(a.kind != a.POSITIONAL_OR_KEYWORD for a in sig.parameters.values())
        ):
            return None
        expr = ast.dump(ast.Module(body=body.body, type_ignores=[]))
        if (
            expr == _SHUFFLE
            and tuple(sig.parameters) == ("self", "x", "first_chunk")
            and orig.__defaults__ is not None
            and len(orig.__defaults__) == 1
            and orig.__defaults__[0] is False
        ):
            return _expand(orig, active)
        if (
            expr == _MEAN
            and tuple(sig.parameters) == ("self", "x")
            and not orig.__defaults__
            and orig.__globals__.get("F") is F
        ):
            return _average(orig, active)
    except (TypeError, ValueError, SyntaxError, OSError, AttributeError, IndexError):
        pass
    return None


def _valid(layer, x, attr):
    return (
        type(x) is torch.Tensor
        and x.ndim == 5
        and x.layout == torch.strided
        and x.size(2) == 1
        and x.numel() > 0
        and not x.is_neg()
        and not x.is_conj()
        and all(
            type(vars(layer).get(k)) is int and vars(layer)[k] > 0
            for k in ("out_channels", "factor_s", "factor_t", *attr)
        )
        and layer.out_channels == x.size(1)
    )


def _expand(orig, active):
    @wraps(orig)
    def run(self, x, first_chunk=False):
        stats = active(self, pattern=True)
        if (
            stats is None
            or not _valid(self, x, ("repeats",))
            or type(first_chunk) is not bool
            or self.repeats != self.factor_s**2 * self.factor_t
            or (self.factor_t != 1 and not first_chunk)
            or self.factor_s <= 1
        ):
            return orig(self, x, first_chunk)
        # The crop retains just one of identical temporal planes. Broadcast
        # both spatial axes into new output storage in one allocation.
        b, c, t, h, w = x.shape
        s = self.factor_s
        out = x.new_empty((b, c, t, h * s, w * s))
        out.view(b, c, t, h, s, w, s).copy_(x.unsqueeze(-1).unsqueeze(-3))
        stats["broadcast_expand"] += 1
        return out

    return run


def _average(orig, active):
    @wraps(orig)
    def run(self, x):
        stats = active(self, pattern=True)
        if (
            stats is None
            or not _valid(self, x, ("factor", "group_size"))
            or self.factor_t != 1
            or self.factor != self.factor_s**2
            or self.group_size != self.factor
            or x.size(-1) % self.factor_s
            or x.size(-2) % self.factor_s
            or not x.is_floating_point()
        ):
            return orig(self, x)
        b, c, t, h, w = x.shape
        s = self.factor_s
        if s == 2 and mode() != "portable":
            result = providers.mean2x2(x)
            if result is not None:
                stats["mean2x2"] += 1
                return result
        # pad_t is zero. Skip that full copy. Preserve the ATen reduction
        # geometry, plane order and rounding even on non-CUDA devices.
        z = x.reshape(b, c, t, h // s, s, w // s, s).permute(0, 1, 4, 6, 2, 3, 5).contiguous()
        stats["zero_pad_avoided"] += 1
        return z.view(b, c, s * s, t, h // s, w // s).mean(dim=2)

    return run
