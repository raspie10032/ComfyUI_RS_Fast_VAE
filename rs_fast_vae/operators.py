"""Optional operator rewrites scoped to a single inference call.

No comparisons to device names, model names or specific image dimensions.
The original op is always available. Never alter model parameters.
"""

import ast
import inspect
import textwrap
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from types import MethodType

import torch

from . import bands, chain, downsample, expand, mode, plan, providers, rearrange, strips
from . import bias as handoff

_active = ContextVar("rs_vae_ops", default=None)


_torch_only = ContextVar("rs_vae_torch_only", default=False)


def safe_layers(model, layers=None):
    hooks = torch.nn.modules.module
    if getattr(hooks, "_global_forward_hooks", None) or getattr(
        hooks, "_global_forward_pre_hooks", None
    ):
        return False
    return not any(
        getattr(layer, "_compiled_call_impl", None) is not None
        or layer._forward_pre_hooks
        or layer._forward_hooks
        or layer.training
        or getattr(layer, "sample", False) is True
        or "forward" in vars(layer)
        for layer in (model.modules() if layers is None else layers)
    )


@contextmanager
def operator_scope(model):
    """Plain Torch opt-in, for inference under no_grad or inference_mode only."""
    stats = Counter()
    if (
        not isinstance(model, torch.nn.Module)
        or mode() not in {"auto", "single", "portable"}
        or torch.is_grad_enabled()
        or getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)()
        or not safe_layers(model)
    ):
        yield stats
        return
    token = _torch_only.set(True)
    try:
        with active(model, stats):
            yield stats
    finally:
        _torch_only.reset(token)


@contextmanager
def active(model, stats, layers=None):
    """Do not intercept another VAE, a nested unrelated model or another thread."""
    if layers is None:
        layers = tuple(model.modules())
    token = _active.set(({id(layer) for layer in layers}, stats))
    stage = strips.pending.set(None)
    changed = []
    projections = []
    try:
        _bind_patterns(layers, changed)
        if _point is not None and mode() != "portable" and not _torch_only.get():
            _bind_points(layers, projections)
        yield
    finally:
        strips.pending.reset(stage)
        _active.reset(token)
        for layer, bound in reversed(projections):
            if vars(layer).get("_conv_forward") is bound:
                del layer._conv_forward
        for layer, bound in reversed(changed):
            if vars(layer).get("forward") is bound:
                del layer.forward


def _stats(layer, *, pattern=False):
    if not pattern and _torch_only.get():
        return None
    state = _active.get()
    if state is not None and id(layer) in state[0] and not torch.is_grad_enabled():
        return state[1]
    return None


_point = None


def register_point(fn, narrow, conv2d, conv3d):
    global _point
    _point = fn, narrow, conv2d, conv3d


def _point_wrapper(base, project, key):
    @wraps(base)
    def call(layer, input, weight, bias, *args, **kwargs):
        stats = _stats(layer)
        if (
            stats is not None
            and not args
            and not (kwargs.keys() - {"autopad"})
            and kwargs.get("autopad") in (None, "causal_zero")
        ):
            task = strips.projecting.get()
            if (
                task is not None
                and task[0] is layer
                and key == "point_projection"
                and getattr(project, "__module__", None) == __package__ + ".point"
            ):
                from .point import shortcut_store

                if shortcut_store(input, weight, bias, *task[1:]):
                    stats["project_store"] += 1
                    return task[3]
            y = project(input, weight, bias)
            if y is not None:
                stats[key] += 1
                return y
        return base(layer, input, weight, bias, *args, **kwargs)

    return call


def _bind_points(layers, changed):
    project, narrow, conv2d, conv3d = _point
    wrappers = {}
    for layer in layers:
        if not isinstance(layer, (torch.nn.Conv2d, torch.nn.Conv3d)):
            continue
        base = type(layer)._conv_forward
        if (
            base not in (conv2d, conv3d)
            or "_conv_forward" in vars(layer)
            or layer.groups != 1
            or layer.padding_mode != "zeros"
            or layer.transposed
            or not isinstance(layer.padding, tuple)
            or any(i != 1 for i in layer.stride + layer.dilation)
        ):
            continue
        if not any(layer.padding) and all(i == 1 for i in layer.kernel_size):
            fn, key = project, "point_projection"
        elif (
            base is conv3d
            and layer.kernel_size == (1, 3, 3)
            and layer.padding == (0, 1, 1)
            and layer.in_channels == 144
            and layer.out_channels == 4
        ):
            fn, key = narrow, "narrow_output"
        else:
            continue
        if (base, key) not in wrappers:
            wrappers[base, key] = _point_wrapper(base, fn, key)
        bound = MethodType(wrappers[base, key], layer)
        changed.append((layer, bound))
        layer._conv_forward = bound


def _plain(layer, x):
    w, b = layer.weight, layer.bias
    if type(x) is not torch.Tensor or x.device.type == "cpu" or x.layout != torch.strided:
        return False
    if (
        getattr(layer, "_v_signature", 1) is not None
        or not hasattr(layer, "_v")
        or hasattr(layer, "_prefetch")
        or getattr(layer, "_combined_linear", None) is not None
        or getattr(layer, "weight_function", None)
        or getattr(layer, "bias_function", None)
        or getattr(layer, "weight_lowvram_function", None) is not None
        or getattr(layer, "bias_lowvram_function", None) is not None
    ):
        return False
    for tensor in (w, b):
        if (
            type(tensor) is not torch.nn.Parameter
            or tensor.device.type != "cpu"
            or tensor.dtype not in (torch.float32, torch.bfloat16, torch.float16)
            or getattr(tensor, "_model_dtype", x.dtype) != x.dtype
            or not tensor.is_contiguous()
            or tensor.storage_offset() != 0
        ):
            return False
        storage = tensor.untyped_storage()
        if not getattr(storage, "_comfy_tensor_mmap_refs", None):
            return False
        file_slice = getattr(storage, "_comfy_tensor_file_slice", None)
        if getattr(file_slice, "size", None) != tensor.numel() * tensor.element_size():
            return False
    return True


def _transfer(mm, x, live, b, non_blocking):
    """Submit copies on the host's data stream when both streams support ordering."""
    data = current = None
    # A small off-stream allocation can keep much larger activation buffers
    # from being reused by cudaMallocAsync. Preserve overlap for large casts.
    small = (
        live.numel() * live.element_size() < 8 << 20
        and x.is_cuda
        and not torch.version.hip
        and torch.cuda.get_allocator_backend() == "cudaMallocAsync"
    )
    if (
        not small
        and non_blocking
        and hasattr(mm, "get_data_stream")
        and hasattr(mm, "current_stream")
    ):
        current = mm.current_stream(x.device)
        if current is not None and getattr(current, "device", None) == x.device:
            data = mm.get_data_stream(x.device)
    if data is None or not hasattr(data, "as_context") or not hasattr(current, "wait_stream"):
        return (
            live.to(x.device, non_blocking=non_blocking).to(x.dtype),
            b.to(x.device, non_blocking=non_blocking).to(x.dtype),
        )
    with data.as_context(data):
        weight = live.to(x.device, non_blocking=True).to(x.dtype)
        bias = b.to(x.device, non_blocking=True).to(x.dtype)
    current.wait_stream(data)
    weight.record_stream(current)
    bias.record_stream(current)
    return weight, bias


def _direct(layer, x, mm):
    if (
        mode() == "portable"
        or _torch_only.get()
        or type(x) is not torch.Tensor
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != len(layer.kernel_size) + 2
        or x.ndim not in (4, 5)
        or torch.version.hip
        or torch.cuda.is_current_stream_capturing()
        or _autocast(x)
        or (x.ndim == 5 and (x.size(2) != 1 or layer.kernel_size[0] != 1))
        or getattr(layer, "_pin_state", None) is None
        or not _plain(layer, x)
        or layer.weight.dtype != x.dtype
        or layer.bias.dtype != x.dtype
    ):
        return None
    w, b = layer.weight, layer.bias
    if w.numel() > (32 << 20):
        return None
    # Only our own matched strip loop may share a transfer across adjacent
    # tiles. No retained parameters across blocks, node calls or retries.
    batch = strips.pending.get()
    if batch is not None and id(layer) in batch[0]:
        # The input already forces this cuDNN layout. Materialize the filter
        # once in this block, instead of internally transposing for each strip.
        fmt = torch.channels_last_3d if x.ndim == 5 else torch.channels_last
        packed = (
            layer.kernel_size[-2:] == (3, 3)
            and x.stride(1) == 1
            and x.is_contiguous(memory_format=fmt)
            and not x.is_contiguous()
            and torch.backends.cudnn.enabled
            and torch.backends.cudnn.version() == 92400
            and torch.__version__ == "2.14.0+cu130"
        )
        stream = torch.cuda.current_stream(x.device).cuda_stream
        key = (
            id(layer),
            x.device,
            stream,
            id(w),
            id(b),
            w.data_ptr(),
            b.data_ptr(),
            None if w.is_inference() else w._version,
            None if b.is_inference() else b._version,
        )
        # Keep the original weight for the occasional native-layout tail.
        pair = batch[1].get((key, packed))
        if pair is not None:
            return pair
        if packed and (key, False) in batch[1]:
            weight, bias = batch[1][key, False]
            pair = weight.contiguous(memory_format=fmt), bias
            batch[1][key, True] = pair
            _stats(layer)["packed_filter"] += 1
            return pair
    else:
        batch = None
    for t in (w, b):
        mm.mark_mmap_dirty(t.untyped_storage())
    pair = _transfer(mm, x, w, b, mm.device_supports_non_blocking(x.device))
    _stats(layer)["direct_transfer_bytes"] += (w.numel() + b.numel()) * w.element_size()
    if batch is not None and len(batch[1]) < 12:
        if not packed or x.ndim == 4:
            batch[1][key, False] = pair
        if packed:
            pair = pair[0].contiguous(memory_format=fmt), pair[1]
            _stats(layer)["packed_filter"] += 1
            batch[1][key, True] = pair
    return pair


def _conv2d(orig, mm):
    @wraps(orig)
    def forward(self, input):
        pad = downsample.requested(self, input)
        if _stats(self) is not None:
            args = _direct(self, input, mm)
            if pad is not None and args is not None:
                _stats(self)["implicit_pad"] += 1
                return downsample.apply(input, *args)
            if args is not None:
                state = handoff.take(self, input, args[1])
                if state is not None and type(self)._conv_forward is torch.nn.Conv2d._conv_forward:
                    y = self._conv_forward(input, args[0], None)
                    state.extend((y, args[1]))
                    return y
                return self._conv_forward(input, *args)
        return orig(self, pad(input) if pad is not None else input)

    forward._rs_direct_mm = mm
    return forward


def direct_expand(layer, patch):
    """Use the same cast policy, with a compact channels-last input."""
    mm = getattr(getattr(type(layer), "forward_comfy_cast_weights", None), "_rs_direct_mm", None)
    if (
        _point is None
        or mm is None
        or _stats(layer) is None
        or not getattr(layer, "comfy_cast_weights", False)
        or torch.cuda.get_device_capability(patch.device) != (12, 0)
    ):
        return None
    from . import direct

    if not direct.supported(patch):
        return None
    small = patch.contiguous(memory_format=torch.channels_last)
    pair = _direct(layer, small, mm)
    if pair is None:
        return None
    y = direct.apply(small, pair[0], True)
    return (y, pair[1]) if y is not None else None


def _conv3d(orig, base, mm):
    @wraps(orig)
    def forward(self, input, autopad=None):
        stats = _stats(self)
        if stats is not None and autopad in (None, "causal_zero"):
            pair = _direct(self, input, mm)
            if pair is not None:
                state = handoff.take(self, input, pair[1])
                if state is not None and type(self)._conv_forward is base:
                    y = None
                    block = strips.pending.get()
                    if (
                        block is not None
                        and _point is not None
                        and (self.in_channels, self.out_channels)
                        in ((96, 96), (192, 192), (288, 288), (576, 576), (576, 288), (1152, 576))
                        and self.padding == (0, 1, 1)
                        and self.stride == self.dilation == (1, 1, 1)
                        and self.groups == 1
                        and not self.transposed
                        and self.padding_mode == "zeros"
                        and id(self) in block[0]
                        and base is _point[3]
                        and input.is_contiguous(memory_format=torch.channels_last_3d)
                    ):
                        from . import direct

                        parts = (
                            plan.same_fold(input, self.out_channels, block[1])
                            if direct.supported(input, narrow=self.in_channels in (96, 192))
                            else None
                        )
                        if parts == 1:
                            y = direct.narrow_conv(input, pair[0], pair[1])
                            if y is not None:
                                stats["spatial_bias"] += 1
                                # This output already includes its rounded BF16 bias.
                                return y
                        elif parts:
                            y = direct.apply(input, pair[0], False, parts)
                            if y is not None:
                                stats["folded_conv"] += 1
                    if y is None:
                        y = base(self, input, pair[0], None, autopad=autopad)
                    state.extend((y, pair[1]))
                    return y
                return self._conv_forward(input, *pair, autopad=autopad)
        if (
            stats is None
            or autopad != "causal_zero"
            or type(input) is not torch.Tensor
            or input.ndim != 5
            or input.size(2) != 1
            or _autocast(input)
            or type(self)._conv_forward is not base
            or "_conv_forward" in vars(self)
            or type(self.weight) is not torch.nn.Parameter
            or self.weight.ndim != 5
            or self.weight.size(2) <= 1
            or not _plain(self, input)
        ):
            return orig(self, input, autopad=autopad)
        # The native op already discards the left temporal taps after transfer.
        # Move its exact slice earlier and keep the same Conv3d implementation.
        w, b = self.weight, self.bias
        for tensor in (w, b):
            mm.mark_mmap_dirty(tensor.untyped_storage())
        live = w[:, :, -1:].contiguous()
        non_blocking = mm.device_supports_non_blocking(input.device)
        weight, bias = _transfer(mm, input, live, b, non_blocking)
        result = base(self, input, weight, bias, autopad=autopad)
        stats["temporal_slices"] += 1
        stats["omitted_weight_bytes"] += (w.numel() - live.numel()) * w.element_size()
        return result

    return forward


def _mean(orig, regularizer):
    @wraps(orig)
    def forward(self, z):
        stats = _stats(self)
        if (
            stats is not None
            and type(self) is regularizer
            and getattr(self, "sample", None) is False
            and type(z) is torch.Tensor
            and z.ndim >= 2
            and z.size(1) >= 2
            and z.size(1) % 2 == 0
        ):
            stats["mean_only"] += 1
            return z.chunk(2, dim=1)[0], None
        return orig(self, z)

    return forward


def _autocast(x):
    try:
        return torch.is_autocast_enabled(x.device.type)
    except (TypeError, RuntimeError, AttributeError):
        return True


def _rms(orig, cls, *, tail_zero, scale_name, gain_name):
    @wraps(orig)
    def forward(self, *args, **kwargs):
        if kwargs or len(args) != 1:
            return orig(self, *args, **kwargs)
        x = args[0]
        stats = _stats(self, pattern=True)
        if stats is None:
            return orig(self, x)
        scale = getattr(self, scale_name, None)
        gain = getattr(self, gain_name, None)
        if (
            type(self) is not cls
            or type(x) is not torch.Tensor
            or x.ndim not in (4, 5)
            or not x.is_floating_point()
            or x.layout != torch.strided
            or x.is_neg()
            or _autocast(x)
            or x.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float64)
            or type(scale) is not float
            or type(gain) is not torch.nn.Parameter
            or (tail_zero and (self.bias is not None or self.channel_first is not True))
            or gain.is_neg()
            or tuple(gain.shape) != (x.size(1),) + (1,) * (x.ndim - 2)
        ):
            return orig(self, x)
        if tail_zero and mode() != "portable":
            fused = providers.normalize(x, gain, scale)
            if fused is not None:
                stats["norm_fused"] += 1
                return fused
        # Only reuse the new normalized tensor. Preserve every rounding and +0.
        y = torch.nn.functional.normalize(x, dim=1)
        stats["norm_reuse"] += 1
        y.mul_(scale).mul_(gain.to(x))
        return y.add_(0) if tail_zero else y

    return forward


_strip_owner = ContextVar("rs_vae_strip_owner", default=None)


def _strip_entry(original):
    @wraps(original)
    def call(conv, x, norm=None, scale=1, out=None, accumulate=False):
        if _active.get() is None or _torch_only.get():
            return original(conv, x, norm, scale, out, accumulate)
        token = _strip_owner.set(_stats(conv))
        try:
            return original(conv, x, norm, scale, out, accumulate)
        finally:
            _strip_owner.reset(token)

    return call


def _strips(orig, model):
    @wraps(orig)
    def rows(fn, x, out_elems, scale=1, out=None, accumulate=False):
        # Comfy's strip_conv always returns a new convolution result. When one
        # strip covers the full image there is no halo to crop or buffer to fill.
        state = _active.get()
        if (
            state is not None
            and _strip_owner.get() is state[1]
            and not torch.is_grad_enabled()
            and out is None
            and not accumulate
            and type(x) is torch.Tensor
            and x.ndim == 4
            and max(x.numel(), out_elems) <= model.STRIP_ELEMS
            and getattr(fn, "__module__", None) == model.__name__
            and getattr(fn, "__qualname__", "") == "strip_conv.<locals>.fn"
            and "padded_conv" in fn.__code__.co_names
            and x.size(2) > 0
            and scale in (1, 2)
        ):
            rows = fn(x, 1, 1)
            if rows.is_contiguous(memory_format=torch.channels_last):
                state[1]["strip_copies_avoided"] += 1
                return rows
            return rows.contiguous(memory_format=torch.channels_last)
        return orig(fn, x, out_elems, scale, out, accumulate)

    return rows


def _residual(orig, cls, conv):
    @wraps(orig)
    def forward(self, x, temb=None, conv_carry_in=None, conv_carry_out=None, hidden=None):
        stats = _stats(self)
        if (
            stats is None
            or type(self) is not cls
            or type(x) is not torch.Tensor
            or x.ndim != 4
            or (self.fused_norm and orig.__globals__["fused_norm_served"](x.device, x.dtype))
            or temb is not None
            or conv_carry_in is not None
            or conv_carry_out is not None
            or hidden is not None
            or self.in_channels != self.out_channels
            or type(self.conv1) is not conv
            or type(self.conv2) is not conv
            or "forward_comfy_cast_weights" in vars(self.conv2)
            or "_conv_forward" in vars(self.conv2)
        ):
            return orig(self, x, temb, conv_carry_in, conv_carry_out, hidden)
        # Both convs own their storage. Neither x nor a model parameter is donated.
        h = self.conv1(self.swish(self.norm1(x)))
        # Rebind before conv2. Otherwise the previous conv output stays alive
        # throughout conv2 and adds a full-resolution buffer to the peak.
        h = self.dropout(self.swish(self.norm2(h)))
        h = self.conv2(h)
        if (
            type(h) is torch.Tensor
            and h.shape == x.shape
            and h.stride() == x.stride()
            and h.dtype == x.dtype
            and h.data_ptr() != x.data_ptr()
            and (h.is_contiguous() or h.is_contiguous(memory_format=torch.channels_last))
        ):
            stats["residual_reuse"] += 1
            return torch.add(x, h, out=h)
        return x + h

    return forward


def _rms_expression(fn):
    # Recognize renamed arguments and gain/scale fields structurally. Only
    # ordinary data attributes/parameters may be read by the replacement.
    # Match formulas, not producer classes. A final +0 affects negative zero.
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
        if (
            not isinstance(tree, ast.FunctionDef)
            or tree.decorator_list
            or len(tree.body) != 1
            or not isinstance(tree.body[0], ast.Return)
        ):
            return None
        formula = tree.body[0].value
        owner, arg = fn.__code__.co_varnames[:2]

        class Names(ast.NodeTransformer):
            def visit_Name(self, node):
                if node.id == owner:
                    node.id = "self"
                elif node.id == arg:
                    node.id = "x"
                elif fn.__globals__.get(node.id) is torch.nn.functional:
                    node.id = "F"
                else:
                    raise ValueError("Unknown variable")
                return node

            def visit_Attribute(self, node):
                if (
                    isinstance(node.value, ast.Attribute)
                    and node.value.attr == "nn"
                    and isinstance(node.value.value, ast.Name)
                    and node.value.value.id not in (owner, arg)
                    and fn.__globals__.get(node.value.value.id) is torch
                    and node.attr == "functional"
                ):
                    return ast.Name(id="F", ctx=ast.Load())
                return self.generic_visit(node)

        formula = Names().visit(formula)
        product = (
            formula.left
            if isinstance(formula, ast.BinOp) and isinstance(formula.op, ast.Add)
            else formula
        )
        scale = product.left.right
        gain = product.right.func.value
        if not all(
            isinstance(item, ast.Attribute)
            and isinstance(item.value, ast.Name)
            and item.value.id == "self"
            for item in (scale, gain)
        ):
            return None
        names = scale.attr, gain.attr
        scale.attr, gain.attr = "scale", "gamma"
        for tail_zero, expected in (
            (
                True,
                "F.normalize(x, dim=(1 if self.channel_first else -1))"
                " * self.scale * self.gamma.to(x)"
                " + (self.bias.to(x) if self.bias is not None else 0)",
            ),
            (False, "F.normalize(x, dim=1) * self.scale * self.gamma.to(x)"),
        ):
            if ast.dump(formula) == ast.dump(ast.parse(expected, mode="eval").body):
                return tail_zero, *names
    except (AttributeError, IndexError, SyntaxError, OSError, TypeError, ValueError):
        pass
    return None


def _activation_pair(first, second):
    return (
        type(first) in (torch.nn.GroupNorm, torch.nn.LayerNorm)
        and type(second) in (torch.nn.SiLU, torch.nn.ReLU)
        and not second.inplace
        and not any(
            "forward" in vars(m)
            or m._forward_pre_hooks
            or m._forward_hooks
            or getattr(m, "_compiled_call_impl", None) is not None
            for m in (first, second)
        )
        and _native(
            type(first).forward,
            "torch.nn.modules.normalization",
            ("self", "input"),
            ("group_norm" if type(first) is torch.nn.GroupNorm else "layer_norm",),
        )
        and _native(
            type(second).forward,
            "torch.nn.modules.activation",
            ("self", "input"),
            ("silu" if type(second) is torch.nn.SiLU else "relu",),
        )
    )


def _sequential(orig):
    @wraps(orig)
    def forward(self, input):
        stats = _stats(self, pattern=True)
        if stats is None:
            return orig(self, input)
        prev = None
        for module in self:
            # Only a fresh native norm result with one immediate consumer can
            # be donated. A skip connection, view or an observer breaks the pair.
            if (
                prev is not None
                and _activation_pair(prev, module)
                and type(input) is torch.Tensor
                and input.layout == torch.strided
                and input.numel()
                and input.device.type != "meta"
                and input.dtype in (torch.float32, torch.float64, torch.bfloat16, torch.float16)
                and not _autocast(input)
                and (
                    input.is_contiguous()
                    or input.is_contiguous(memory_format=torch.channels_last)
                    or (
                        input.ndim == 5
                        and input.is_contiguous(memory_format=torch.channels_last_3d)
                    )
                )
            ):
                stats["activation_reuse"] += 1
                if type(module) is torch.nn.SiLU:
                    input = torch.nn.functional.silu(input, inplace=True)
                else:
                    input = torch.nn.functional.relu(input, inplace=True)
                prev = None
            else:
                old = input
                input = module(input)
                prev = (
                    module
                    if (
                        type(module) in (torch.nn.GroupNorm, torch.nn.LayerNorm)
                        and type(old) is torch.Tensor
                        and type(input) is torch.Tensor
                        and input.layout == old.layout == torch.strided
                        and input.untyped_storage() is not old.untyped_storage()
                    )
                    else None
                )
                del old
        return input

    return forward


def _bind_patterns(layers, changed):
    """Recognize operations in the current graph without importing its producer.

    Only borrow the instance's forward slot while the call is active. No changes
    to torch.nn base classes or additions to model state_dict. Match once per
    implementation in this call. Never remember model instances across calls.
    """
    candidates = []
    seqs = {}
    rules = {}
    forms = {}
    conv_rules = {}
    # Check each method signature once within this invocation. Do not hold a
    # model, a bound method, or a decision for any future queue.
    methods = {}

    def check(fn, module, params, names):
        if not inspect.isfunction(fn):
            return False
        key = (fn, module, params, names)
        if key not in methods:
            methods[key] = _native(fn, module, params, names)
        return methods[key]

    allow_fusion = mode() != "portable" and bool(providers._activations)
    for layer in sorted(layers, key=lambda m: type(m) is torch.nn.Sequential):
        if "forward" in vars(layer) or getattr(layer, "_compiled_call_impl", None) is not None:
            continue
        cls = type(layer)
        orig = getattr(cls, "forward", None)
        code = getattr(orig, "__code__", None)
        if (
            allow_fusion
            and code
            and "strip_apply" in code.co_names
            and "resample" in code.co_names
            and not _torch_only.get()
        ):
            if cls not in forms:
                forms[cls] = strips.match_upsample(orig)
            if not forms[cls]:
                continue
            fn = strips.upsample(orig, forms[cls], _stats)
        elif code and "strip_apply" in code.co_names and "residual" in code.co_names:
            candidates.append(layer)
            continue
        elif (
            not _torch_only.get()
            and code
            and "upsamples" in code.co_names
            and "avg_shortcut" in code.co_names
        ):
            fn = expand.bind(layer, _stats, forms)
            if fn is None:
                continue
        elif (
            code
            and "permute" in code.co_names
            and ("repeat_interleave" in code.co_names or "mean" in code.co_names)
        ):
            if cls not in forms:
                forms[cls] = rearrange.match(orig, _stats)
            fn = forms[cls]
            if fn is None:
                continue
        elif cls is torch.nn.Sequential:
            if len(layer) < 2 or not check(
                orig, "torch.nn.modules.container", ("self", "input"), ()
            ):
                continue
            items = tuple(layer)
            parts = chain.plan(items, rules, check, conv_rules) if allow_fusion else None
            if allow_fusion and not _torch_only.get() and downsample.pair(items):
                fn = downsample.bind(orig, items, _stats, _plain)
            elif parts:
                seqs[id(layer)] = parts
                fn = chain.fused(orig, parts, _stats)
            elif any(_activation_pair(a, b) for a, b in zip(items, items[1:], strict=False)):
                fn = _sequential(orig)
            else:
                continue
        else:
            code = getattr(orig, "__code__", None)
            if code is None or "normalize" not in code.co_names:
                continue
            if cls not in rules:
                matched = (
                    not hasattr(orig, "__wrapped__")
                    and code.co_argcount == 2
                    and not code.co_posonlyargcount
                    and code.co_kwonlyargcount == 0
                    and not code.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS)
                    and not orig.__defaults__
                    and not code.co_freevars
                )
                rules[cls] = _rms_expression(orig) if matched else None
            match = rules[cls]
            if match is None:
                continue
            tail_zero, scale, gain = match
            if scale not in vars(layer) or gain not in layer._parameters:
                continue
            if tail_zero and not (
                "channel_first" in vars(layer)
                and ("bias" in vars(layer) or "bias" in layer._parameters)
            ):
                continue
            fn = _rms(orig, cls, tail_zero=tail_zero, scale_name=scale, gain_name=gain)
        bound = MethodType(fn, layer)
        try:
            layer.forward = bound
        except (TypeError, AttributeError, RuntimeError):
            continue
        changed.append((layer, bound))
    approved = {}
    for layer in candidates:
        block = layer._modules.get("residual")
        if id(block) not in seqs or "shortcut" not in layer._modules:
            continue
        cls = type(layer)
        if cls not in forms:
            forms[cls] = strips.match(cls.forward)
        if forms[cls] is None or not strips.eligible(layer, seqs[id(block)], conv_rules):
            continue
        bound = MethodType(strips.residual(cls.forward, forms[cls], _stats), layer)
        try:
            layer.forward = bound
        except (TypeError, AttributeError, RuntimeError):
            continue
        changed.append((layer, bound))
        parts = seqs[id(block)]
        approved[layer] = forms[cls], parts[0][-1].in_channels, parts[-1][-1].out_channels
    if approved and not _torch_only.get():
        for group in layers:
            if "upsamples" not in group._modules or "head" not in group._modules:
                continue
            fn = bands.bind(group, approved, _stats, seqs.get(id(group.head)))
            if fn is None:
                continue
            bound = MethodType(fn, group)
            group.forward = bound
            changed.append((group, bound))


def _causal_slice(base):
    # Verify the slice itself, not the presence of a string literal or the version.
    try:
        source = textwrap.dedent(inspect.getsource(base))
        body = ast.parse(source).body[0].body
        expected = ast.parse(
            'if autopad == "causal_zero":\n    weight = weight[:, :, -input.shape[2]:, :, :]'
        ).body[0]
        return ast.dump(body[0]) == ast.dump(expected)
    except (AttributeError, IndexError, SyntaxError, OSError, TypeError, ValueError):
        return False


def _native(fn, module, params, names, *, defaults=()):
    # The wrappers forward optional arguments positionally or by their old name.
    # A changed default or keyword-only parameter is a different calling convention.
    if not inspect.isfunction(fn):
        return False
    sig = inspect.signature(fn, follow_wrapped=False)
    if tuple(sig.parameters) != params:
        return False
    expected = (inspect.Parameter.empty,) * (len(params) - len(defaults)) + defaults
    for arg, default in zip(sig.parameters.values(), expected, strict=True):
        if arg.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD:
            return False
        if type(arg.default) is not type(default) or arg.default != default:
            return False
    return (
        getattr(fn, "__module__", None) == module
        and not hasattr(fn, "__wrapped__")
        and hasattr(fn, "__code__")
        and set(names).issubset(fn.__code__.co_names)
    )


def install(mm):
    # Hook only Comfy's operator classes. Calls outside active() take the unmodified op.
    enabled = ["norm_reuse", "activation_reuse"]
    try:
        import comfy.ops as ops

        conv = ops.disable_weight_init.Conv3d
        orig, base = conv.forward_comfy_cast_weights, conv._conv_forward
        if (
            callable(getattr(mm, "mark_mmap_dirty", None))
            and callable(getattr(mm, "device_supports_non_blocking", None))
            and _native(
                orig,
                ops.__name__,
                ("self", "input", "autopad"),
                ("CastBiasWeightContext", "_conv_forward"),
                defaults=(None,),
            )
            and base.__module__ == ops.__name__
            and not hasattr(base, "__wrapped__")
            and _causal_slice(base)
        ):
            conv.forward_comfy_cast_weights = _conv3d(orig, base, mm)
            enabled.append("temporal_slices")
            two = ops.disable_weight_init.Conv2d
            if _native(
                two.forward_comfy_cast_weights,
                ops.__name__,
                ("self", "input"),
                ("CastBiasWeightContext", "_conv_forward"),
            ):
                two.forward_comfy_cast_weights = _conv2d(two.forward_comfy_cast_weights, mm)
                enabled.append("direct_transfer")
    except (ImportError, AttributeError, TypeError, ValueError, OSError, RuntimeError):
        pass
    try:
        from comfy.ldm.models import autoencoder as ae

        cls = ae.DiagonalGaussianRegularizer
        orig = cls.forward
        dist = ae.DiagonalGaussianDistribution
        if (
            _native(
                orig, ae.__name__, ("self", "z"), ("DiagonalGaussianDistribution", "sample", "mode")
            )
            and dist.mode.__code__.co_names == ("mean",)
            and "chunk" in dist.__init__.__code__.co_names
        ):
            cls.forward = _mean(orig, cls)
            enabled.append("mean_only")
    except (ImportError, AttributeError, TypeError, ValueError, OSError, RuntimeError):
        pass
    try:
        from comfy.ldm.modules.diffusionmodules import model

        if _native(
            model.strip_rows,
            model.__name__,
            ("fn", "x", "out_elems", "scale", "out", "accumulate"),
            ("STRIP_ELEMS", "narrow", "copy_"),
            defaults=(1, None, False),
        ) and _native(
            model.strip_conv,
            model.__name__,
            ("conv", "x", "norm", "scale", "out", "accumulate"),
            ("strip_rows",),
            defaults=(None, 1, None, False),
        ):
            model.strip_conv = _strip_entry(model.strip_conv)
            model.strip_rows = _strips(model.strip_rows, model)
            enabled.append("strip_copies_avoided")
    except (ImportError, AttributeError, TypeError, ValueError, OSError, RuntimeError):
        pass
    try:
        import comfy.ops as ops
        from comfy.ldm.modules.diffusionmodules import model

        cls = model.ResnetBlock
        if _native(
            cls.forward,
            model.__name__,
            ("self", "x", "temb", "conv_carry_in", "conv_carry_out", "hidden"),
            (
                "conv_carry_causal_3d",
                "norm1",
                "norm2",
                "dropout",
                "swish",
                "fused_norm",
                "fused_norm_served",
                "conv1",
                "conv2",
            ),
            defaults=(None, None, None, None),
        ) and _native(
            ops.disable_weight_init.Conv2d.forward_comfy_cast_weights,
            ops.__name__,
            ("self", "input"),
            ("_conv_forward",),
        ):
            cls.forward = _residual(cls.forward, cls, ops.disable_weight_init.Conv2d)
            enabled.append("residual_reuse")
    except (ImportError, AttributeError, TypeError, ValueError, OSError, RuntimeError):
        pass
    return enabled
