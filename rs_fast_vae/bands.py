"""Stream valid rows across consecutive, spatially local residual blocks.

Each layer retains its original strip and convolution extents. For two
radius-one convolutions the consumer needs two rows on either side. Only
completed interior rows may cross a block boundary, never its padded output.
There are no cross-invocation resources or shape tables.
"""

import ast
import inspect
import textwrap
from contextlib import ExitStack
from functools import wraps

import torch
from torch import nn

from . import chain, expand, norm, plan, strips


class Window:
    """Produce a monotone sequence of views. Each expires at the next read."""

    def __init__(self, sample, channels, height, width, step, request, produce):
        self.stop = self.base = 0
        self.step, self.height = step, height
        # At most step-1 extra rows are produced by rounding the request up.
        # At refill, at most request-1 old rows survive. If end-base exceeds
        # this capacity then low-base > request-1, so the copy is disjoint.
        # Retain the same plane alignment when an odd step shrinks a window.
        cap = 2 * request + step - 2
        self.capacity = min(height, cap + cap % 2)
        self.rows = sample.new_empty(1, channels, 1, self.capacity, width)
        self.produce = produce
        self.request = request

    def read(self, low, high):
        if not (self.base <= low < high <= self.height and high - low <= self.request):
            raise ValueError("Invalid row dependency")
        if high > self.stop:
            end = min(self.height, -(-high // self.step) * self.step)
            if end - self.base > self.capacity:
                keep = self.stop - low
                if keep > 0:
                    self.rows.narrow(3, 0, keep).copy_(self.rows.narrow(3, low - self.base, keep))
                self.base = low
            while self.stop < end:
                start = self.stop
                stop = min(start + self.step, self.height)
                self.produce(start, stop, self.rows.narrow(3, start - self.base, stop - start))
                self.stop = stop
        return self.rows.narrow(3, low - self.base, high - low)


def _stage(layer, read, height, stats, stack, split=False, head=None):
    members = {id(m) for m in layer.residual if isinstance(m, nn.Conv3d)}
    members.add(id(layer.shortcut))
    weights = {}
    stack.callback(members.clear)
    stack.callback(weights.clear)
    sink = [layer.residual, None, split]
    stack.callback(sink.clear)

    def produce(start, end, target):
        lo = max(0, start - 2)
        patch = read(lo, min(height, end + 2))
        stage = strips.pending.set((members, weights))
        token = chain.deferred.set(sink)
        try:
            y = layer.residual(patch).narrow(-2, start - lo, end - start)
            if head is not None:
                interior = patch.narrow(-2, start - lo, end - start)
                if not norm.residual_head(y, sink[1], interior, head[0], target, head[1]):
                    raise norm.SplitUnavailable
                stats["residual_head"] += 1
            else:
                strips._store(layer, patch, y, sink[1], target, start - lo, stats)
        finally:
            sink[1] = None
            chain.deferred.reset(token)
            strips.pending.reset(stage)

    return produce


def _step(c, h, w, budget):
    return -(-h // -(-c * h * w // budget))


def _head_size(x, conv, h, w, step):
    """Keep the final spatial operator and its exact reduction on the host."""
    if (
        not isinstance(conv, nn.Conv3d)
        or not chain._single_frame(type(conv).forward)
        or conv.kernel_size != (1, 3, 3)
        or conv.padding != (0, 1, 1)
        or conv.stride != (1, 1, 1)
        or conv.dilation != (1, 1, 1)
        or conv.padding_mode != "zeros"
        or conv.groups != 1
        or conv.transposed
        or not 1 <= conv.out_channels <= 16
        or not getattr(conv, "comfy_cast_weights", False)
        or getattr(type(conv)._conv_forward, "__module__", None) != "comfy.ops"
        or "forward" in vars(conv)
        or "forward_comfy_cast_weights" in vars(conv)
        or getattr(conv, "weight_function", None)
        or getattr(conv, "bias_function", None)
        or getattr(conv, "weight_lowvram_function", None) is not None
        or getattr(conv, "bias_lowvram_function", None) is not None
        or type(conv.bias) is not nn.Parameter
        or type(conv.weight) is not nn.Parameter
        or not conv.weight.is_contiguous()
        or not conv.bias.is_contiguous()
        or x.dtype != torch.bfloat16
        or conv.weight.dtype != x.dtype
        or conv.bias.dtype != x.dtype
        or torch.cuda.current_device() != x.device.index
        or torch.cuda.is_current_stream_capturing()
        or not torch.backends.cudnn.enabled
        or torch.backends.cudnn.version() != 92400
        or torch.backends.cudnn.benchmark
        or torch.backends.cudnn.deterministic
        or torch.are_deterministic_algorithms_enabled()
    ):
        return 0
    size = max(32, ((2 * step + 17) // 16) * 16)
    if h <= 4 * size + step:
        return 0
    c, d = conv.in_channels, conv.out_channels
    # The optional narrow projection can expand the output lanes to 16.
    # Check both invocations when the host binding permits that projection.
    widths = {d}
    if (c, d) == (144, 4) and torch.cuda.get_device_capability(x.device) == (12, 0):
        if h % 16 or w % 16:
            return 0
        widths.add(16)
    with plan.convolution_scope() as q:
        if q is None:
            return 0
        try:
            for width in widths:
                source = q.read(h, w, c, width, 1)
                if source not in (
                    (22, {2: 2, 13: 0, 14: 3, 18: 0, 23: 0}),
                    (22, {2: 16, 13: 0, 14: 3, 18: 1, 23: 0}),
                ) or source != q.read(size, w, c, width, 1):
                    return 0
        except (AttributeError, OSError, RuntimeError, ValueError, TypeError):
            return 0
    return size


def _project_rows(x, conv, h, w, step, size, produce, stats):
    # Write each norm/SiLU result straight into the final convolution input.
    # The seam needs two source rows: one pending output and its upper neighbour.
    tile = x.new_empty(1, conv.in_channels, 1, size, w)
    out = x.new_empty(1, conv.out_channels, 1, h, w)
    local = ({id(conv)}, {})
    span = 2 * step
    for start in range(0, h, span):
        stop = min(h, start + span)
        offset = 2 if start else 0
        limit = offset + stop - start
        # Upstream readers must retain their own packed filter context.
        for a in range(start, stop, step):
            b = min(a + step, stop)
            produce(a, b, tile.narrow(3, offset + a - start, b - a))
        if limit < size:
            # No uninitialized input, including for discarded lanes.
            tile.narrow(3, limit, size - limit).zero_()
        token = strips.pending.set(local)
        try:
            lo = 1 if start else 0
            hi = limit if stop == h else limit - 1
            pos = start - offset + lo
            out.narrow(3, pos, hi - lo).copy_(conv(tile).narrow(3, lo, hi - lo))
        finally:
            strips.pending.reset(token)
        if stop < h and limit > 2:
            tile.narrow(3, 0, 2).copy_(tile.narrow(3, limit - 2, 2))
        stats["head_tiles"] += 1
    return out


def run(x, layers, channels, budget, stats, initial=None, head=None, projection=None):
    h, w = x.shape[-2:]
    if initial is not None:
        h, w = 2 * h, 2 * w
    steps = [_step(c, h, w, budget) for c in channels[:-1]]

    def read(low, high):
        return x[:, :, :, low:high]

    if initial is not None:
        read = initial
    with ExitStack() as stack:
        for i, layer in enumerate(layers):
            split = channels[i] * h * w * x.element_size() >= 2**31
            produce = _stage(
                layer, read, h, stats, stack, split, head if i + 1 == len(layers) else None
            )
            if i + 1 == len(layers):
                if projection is not None:
                    conv, size = projection
                    result = _project_rows(x, conv, h, w, steps[i], size, produce, stats)
                    stats["band_chains"] += 1
                    return result
                out = x.new_empty(1, channels[-1], 1, h, w)
                for start in range(0, h, steps[i]):
                    end = min(h, start + steps[i])
                    produce(start, end, out[:, :, :, start:end])
                stats["band_chains"] += 1
                return out
            window = Window(x, channels[i + 1], h, w, steps[i], steps[i + 1] + 4, produce)
            read = window.read
            stats["band_rows_avoided"] += h - window.capacity


# Match the single-frame decoder arm in the ComfyUI host (GPL-3.0).
# The temporal path, other layouts and other surrounding code are never replaced.
_IMAGE = ast.parse("""
def forward(self, x, feat_cache=None, feat_idx=[0], first_chunk=False):
    x = self.conv1(x)
    for layer in self.middle:
        x = layer(x)
    for layer in self.upsamples:
        x = layer(x, first_chunk=first_chunk)
    for layer in self.head:
        x = layer(x)
    return x
""").body[0]


def _image_loop(fn):
    if not inspect.isfunction(fn) or hasattr(fn, "__wrapped__") or fn.__code__.co_freevars:
        return False
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
        if len(tree.body) != 5 or tree.decorator_list:
            return False
        for idx in range(4):
            body = tree.body if not idx else tree.body[idx].body
            if idx and len(body) != 1:
                return False
            branch = body[0]
            if not isinstance(branch, ast.If):
                return False
            test = "feat_cache is not None"
            if idx in (1, 3):
                name = "ResidualBlock" if idx == 1 else "CausalConv3d"
                test = f"isinstance(layer, {name}) and " + test
                if not isinstance(fn.__globals__.get(name), type):
                    return False
            if ast.dump(branch.test) != ast.dump(ast.parse(test, mode="eval").body):
                return False
            body[:1] = branch.orelse
        return ast.dump(tree) == ast.dump(_IMAGE)
    except (TypeError, AttributeError, ValueError, SyntaxError, OSError, IndexError):
        return False


def _terminal(group, approved, host):
    if "forward" in vars(group) or getattr(group, "avg_shortcut", 1) is not None:
        return None
    try:
        if not expand._matches(type(group).forward, expand._PARENT):
            return None
    except (OSError, TypeError, SyntaxError, IndexError, AttributeError):
        return None
    seq = group._modules.get("upsamples")
    if type(seq) is not nn.Sequential or not len(seq):
        return None
    layers = tuple(seq)
    if any(m not in approved or approved[m][0] is not host for m in layers):
        return None
    channels = [approved[m][1] for m in layers] + [approved[layers[-1]][2]]
    if any(approved[m][2] != channels[i + 1] for i, m in enumerate(layers)):
        return None
    return layers, channels


def _reduction(c, pixels, itemsize):
    """Return the full-plane norm tree. Reject straddling and multi-split cases.

    The largest possible original patch spans c planes. Even the smallest
    patch spans over c-1 planes. Neither estimate depends on the new pitch.
    """
    if c * pixels * itemsize < 2**31:
        return 1
    if (
        (c - 1) * pixels * itemsize >= 2**31
        and (c // 2) * pixels * itemsize < 2**31
        and 128 <= c <= 320
        and c % 32 == 0
    ):
        return 2
    return 0


def _saves_space(x, channels, budget):
    # Preserve vector alignment of every channel plane and every halo.
    if (
        type(x) is not torch.Tensor
        or x.ndim != 5
        or x.size(0) != 1
        or x.size(2) != 1
        or not x.is_contiguous()
        or x.is_neg()
        or not x.is_floating_point()
        or x.layout != torch.strided
        or x.device.type in ("mps", "meta")
        or x.data_ptr() % 16
        or x.size(-1) % 4
        or torch.is_autocast_enabled(x.device.type)
        or type(budget) is not int
        or budget <= 0
    ):
        return False
    h, w = 2 * x.size(-2), 2 * x.size(-1)
    if min(channels) * h * w <= budget or max(channels) * h * w >= 2**31:
        return False
    for c in channels[:-1]:
        halves = _reduction(c, h * w, x.element_size())
        if not halves:
            return False
        if halves == 2 and (
            not norm._supports(x.device, x.dtype)
            or torch.__version__ != "2.14.0+cu130"
            or w < 128
            or torch.cuda.current_device() != x.device.index
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
    sizes = [_step(c, h, w, budget) for c in channels[:-1]]
    prev = 2 * _step(channels[0] * 4, h // 2, w // 2, budget)
    # Only interleave if the working set of all windows is smaller
    # than one full upsample. The full output still belongs to the host.
    cost = 0
    for c, step in zip(channels[:-1], sizes, strict=True):
        cost += 2 * c * (step + 4 + prev - 1)
        prev = step
    return cost < channels[0] * h


def _head(x, parts, layer, channels):
    if (
        not parts
        or len(parts) != 1
        or type(layer.shortcut) is not nn.Identity
        or not 64 <= channels <= 320
        or channels % 16
        or not norm._supports(x.device, x.dtype)
        or torch.__version__ != "2.14.0+cu130"
        or channels * x.size(-2) * x.size(-1) * 8 >= 2**31
    ):
        return None
    first, act, scale, gain, conv = parts[0]
    g = getattr(first, gain)
    if (
        type(g) is not nn.Parameter
        or g.shape != (channels, 1, 1, 1)
        or not g.is_contiguous()
        or g.dtype != x.dtype
        or g.device != x.device
        or g.is_neg()
        or conv.in_channels != channels
        or first.channel_first is not True
        or first.bias is not None
        or type(getattr(first, scale)) is not float
    ):
        return None
    return g, getattr(first, scale)


def bind(decoder, approved, active, parts=None):
    orig = type(decoder).forward
    groups = decoder._modules.get("upsamples")
    if (
        "forward" in vars(decoder)
        or type(groups) is not nn.Sequential
        or len(groups) < 2
        or not _image_loop(orig)
    ):
        return None
    up, last = groups[-2], groups[-1]
    bound = vars(up).get("forward")
    info = getattr(bound, "_rs_fill", None)
    if not info or bound.__self__ is not up:
        return None
    execute, host, sc = info
    terminal = _terminal(last, approved, host)
    if not terminal:
        return None
    layers, channels = terminal
    head_modules = tuple(decoder.head) if parts else None

    @wraps(orig)
    def call(self, x, feat_cache=None, feat_idx=orig.__defaults__[1], first_chunk=False):
        stats = active(self, pattern=True)
        if (
            stats is None
            or feat_cache is not None
            or type(first_chunk) is not bool
            or self.upsamples is not groups
            or len(groups) < 2
            or groups[-2] is not up
            or groups[-1] is not last
            or vars(up).get("forward") is not bound
            or last.avg_shortcut is not None
            or tuple(last.upsamples) != layers
            or sc.out_channels != channels[0]
            or any(type(m).forward.__globals__.get("strip_apply") is not host for m in layers)
        ):
            return orig(self, x, feat_cache, feat_idx, first_chunk)
        x = self.conv1(x)
        for layer in self.middle:
            x = layer(x)
        for layer in tuple(groups)[:-2]:
            x = layer(x, first_chunk=first_chunk)

        budget = host.__globals__.get("STRIP_ELEMS")
        used = False
        head = projection = None
        if _saves_space(x, channels, budget):
            if head_modules and tuple(self.head) == head_modules and len(head_modules) == 3:
                head = _head(x, parts, layers[-1], channels[-1])

            def consume(fill, step, main, skip):
                nonlocal used, projection
                used = True
                h, w = 2 * main.size(-2), 2 * main.size(-1)
                request = _step(channels[0], h, w, budget) + 4

                def produce(a, b, dest):
                    fill(a // 2, b // 2, dest.squeeze(2))

                rows = Window(main, channels[0], h, w, step * 2, request, produce)
                stats["band_rows_avoided"] += h - rows.capacity
                stats["streamed_expansion"] += 1
                if head is not None:
                    conv = head_modules[-1]
                    size = _head_size(main, conv, h, w, _step(channels[-2], h, w, budget))
                    if size:
                        projection = (conv, size)
                return run(
                    main.unsqueeze(2), layers, channels, budget, stats, rows.read, head, projection
                )

            # No partially processed bands or their counters survive a declined kernel.
            # Leave the handler before retrying so traceback frames release their buffers.
            snapshot = stats.copy()
            retry = False
            try:
                x = execute(up, x, None, type(up).forward.__defaults__[1], first_chunk, consume)
            except norm.SplitUnavailable:
                retry = True
            if retry:
                stats.clear()
                stats.update(snapshot)
                used = False
                x = up(x, first_chunk=first_chunk)
            if not used:
                x = last(x, first_chunk=first_chunk)
        else:
            x = up(x, first_chunk=first_chunk)
            x = last(x, first_chunk=first_chunk)
        if used and head is not None:
            return x if projection is not None else head_modules[-1](x)
        for layer in self.head:
            x = layer(x)
        return x

    return call
