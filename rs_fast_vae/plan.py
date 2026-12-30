"""Read the current cuDNN convolution heuristic without executing a convolution.

Optional and deliberately restricted to the ABI used by the BF16 kernel pack.
The caller handles unsupported engines by using the native operation. No VAE,
tensor, descriptor, shape selection or timing survives the node call.
"""

import ctypes as ct
from contextlib import contextmanager
from contextvars import ContextVar
from math import prod
from threading import current_thread, local
from weakref import finalize

import torch

from . import compat, cudnn
from .cudnn import Attr, Desc, Knob, Type

_PTR = ct.c_void_p
_I64 = ct.c_int64
_current = ContextVar("rs_conv_query", default=None)


def _ok(status):
    if status:
        raise RuntimeError(f"cuDNN descriptor status {status}")


def _destroy(destroy, handle, ctx, uid):
    # An external context may already be gone or its address reused. Never
    # switch to an unrelated context, including during worker teardown.
    from cuda.bindings import driver

    err, actual = driver.cuCtxGetId(ctx)
    if err or int(actual) != uid or driver.cuCtxPushCurrent(ctx)[0]:
        return
    try:
        destroy(handle)
    finally:
        driver.cuCtxPopCurrent()


class _Runtime:
    """One cuDNN handle per host thread and CUDA context, for heuristics only."""

    def __init__(self, ctx, uid):
        lib = ct.CDLL(torch._C.__file__)
        cudnn.bind(lib)
        if lib.cudnnGetVersion() != compat.CUDNN_VERSION:
            raise RuntimeError("Unrecognized cuDNN ABI")
        self.lib = lib
        self.handle = _PTR()
        _ok(lib.cudnnCreate(ct.byref(self.handle)))
        # Do not call into a torn-down CUDA runtime at interpreter shutdown.
        finalizer = finalize(self, _destroy, lib.cudnnDestroy, self.handle, ctx, uid)
        finalizer.atexit = False


_local = local()


def _runtime(ctx, uid):
    if not hasattr(_local, "handles"):
        _local.handles = {}
    if uid not in _local.handles:
        _local.handles[uid] = _Runtime(ctx, uid)
    return _local.handles[uid]


class Query:
    """Descriptor constants follow cudnn_graph.h 9.24 (BF16, FP32 accumulation)."""

    def __init__(self, context_id=None):
        ctx, self.uid = compat.current_context()
        if context_id is not None and self.uid != context_id:
            raise RuntimeError("Unexpected CUDA context")
        self.thread = current_thread()
        self.device = torch.cuda.current_device()
        self._owner = _runtime(ctx, self.uid)
        self.lib = self._owner.lib
        self.handle = self._owner.handle
        self.descriptors = []
        self.orders = {}

    def accepts(self, device):
        if (
            self.handle is None
            or current_thread() is not self.thread
            or device.type != "cuda"
            or device.index != self.device
            or self.descriptors
        ):
            return False
        try:
            return compat.current_context()[1] == self.uid
        except (RuntimeError, TypeError, ValueError, AttributeError):
            return False

    def close(self):
        self.handle = None
        self.orders.clear()
        self._owner = None

    def new(self, kind):
        p = _PTR()
        _ok(self.lib.cudnnBackendCreateDescriptor(kind, ct.byref(p)))
        self.descriptors.append(p)
        return p

    def make(self, kind, *attrs):
        p = self.new(kind)
        for name, typ, *values in attrs:
            data = (cudnn.STORAGE[typ] * len(values))(*values)
            _ok(self.lib.cudnnBackendSetAttribute(p, name, typ, _I64(len(values)), data))
        _ok(self.lib.cudnnBackendFinalize(p))
        return p

    def get(self, p, name, typ=Type.INT64, kind=None, count=1):
        n = _I64()
        data = (cudnn.STORAGE[typ] * count)()
        if kind is not None:
            for i in range(count):
                data[i] = self.new(kind)
        _ok(self.lib.cudnnBackendGetAttribute(p, name, typ, _I64(count), ct.byref(n), data))
        if n.value == 0 and name == Attr.ENGINECFG_KNOB_CHOICES:
            return []
        if n.value < 1 or n.value > count:
            raise RuntimeError(f"Unexpected attribute count {name}: {n.value}")
        if kind is None:
            return data[0]
        return [_PTR(v) for v in data[: n.value]]

    def tensor(self, uid, dims, *, channels_last=False):
        strides = [prod(dims[i + 1 :]) for i in range(len(dims))]
        if channels_last:
            _, c, *spatial = dims
            strides = [
                prod(spatial) * c,
                1,
                *(prod(spatial[i + 1 :]) * c for i in range(len(spatial))),
            ]
        return self.make(
            Desc.TENSOR,
            (Attr.TENSOR_DATA_TYPE, Type.DATA_TYPE, cudnn.DATA_BFLOAT16),
            (Attr.TENSOR_DIMENSIONS, Type.INT64, *dims),
            (Attr.TENSOR_STRIDES, Type.INT64, *strides),
            (Attr.TENSOR_UNIQUE_ID, Type.INT64, ord(uid)),
            (Attr.TENSOR_BYTE_ALIGNMENT, Type.INT64, 32),
        )

    def read(self, h, w, c, d, stride, *, batch=1, channels_last=False, implicit=False):
        if not self.accepts(torch.device("cuda", self.device)):
            raise RuntimeError("Inactive or nested query")
        try:
            spatial = (1,) if stride == 1 else ()
            # The host explicitly pads right and bottom before a stride-two convolution.
            if stride == 2 and not implicit:
                ih, iw, oh, ow, s, pad = h + 1, w + 1, h // 2, w // 2, 2, (0, 0)
            elif stride == 2:
                ih, iw, oh, ow, s, pad = h, w, h // 2 + 1, w // 2 + 1, 2, (2, 2)
            elif stride == -2:
                ih, iw, oh, ow, s, pad = 2 * h, 2 * w, 2 * h, 2 * w, 1, (1, 1)
            else:
                ih, iw, oh, ow, s, pad = h, w, h, w, 1, (0, 1, 1)
            x = self.tensor("x", (batch, c, *spatial, ih, iw), channels_last=channels_last)
            y = self.tensor("y", (batch, d, *spatial, oh, ow), channels_last=channels_last)
            weight = self.tensor("w", (d, c, *spatial, 3, 3), channels_last=channels_last)
            conv = self.make(
                Desc.CONVOLUTION,
                (Attr.CONVOLUTION_SPATIAL_DIMS, Type.INT64, len(pad)),
                (Attr.CONVOLUTION_COMP_TYPE, Type.DATA_TYPE, cudnn.DATA_FLOAT),
                (Attr.CONVOLUTION_CONV_MODE, Type.CONVOLUTION_MODE, cudnn.CROSS_CORRELATION),
                (Attr.CONVOLUTION_DILATIONS, Type.INT64, *spatial, 1, 1),
                (Attr.CONVOLUTION_FILTER_STRIDES, Type.INT64, *spatial, s, s),
                (Attr.CONVOLUTION_POST_PADDINGS, Type.INT64, *pad),
                (Attr.CONVOLUTION_PRE_PADDINGS, Type.INT64, *pad),
            )
            descriptor = Type.BACKEND_DESCRIPTOR
            op = self.make(
                Desc.OPERATION_CONVOLUTION_FORWARD,
                (Attr.OPERATION_CONVOLUTION_FORWARD_X, descriptor, x),
                (Attr.OPERATION_CONVOLUTION_FORWARD_Y, descriptor, y),
                (Attr.OPERATION_CONVOLUTION_FORWARD_W, descriptor, weight),
                (Attr.OPERATION_CONVOLUTION_FORWARD_CONV_DESC, descriptor, conv),
                (Attr.OPERATION_CONVOLUTION_FORWARD_ALPHA, Type.FLOAT, 1.0),
                (Attr.OPERATION_CONVOLUTION_FORWARD_BETA, Type.FLOAT, 0.0),
            )
            graph = self.make(
                Desc.OPERATIONGRAPH,
                (Attr.OPERATIONGRAPH_HANDLE, Type.HANDLE, self.handle),
                (Attr.OPERATIONGRAPH_OPS, descriptor, op),
            )
            heur = self.make(
                Desc.ENGINEHEUR,
                (Attr.ENGINEHEUR_OPERATION_GRAPH, descriptor, graph),
                (Attr.ENGINEHEUR_MODE, Type.HEUR_MODE, cudnn.HEUR_MODE_INSTANT),
            )
            cfg = self.get(heur, Attr.ENGINEHEUR_RESULTS, descriptor, Desc.ENGINECFG)[0]
            engine = self.get(cfg, Attr.ENGINECFG_ENGINE, descriptor, Desc.ENGINE)[0]
            engine_id = self.get(engine, Attr.ENGINE_GLOBAL_INDEX)
            choices = self.get(cfg, Attr.ENGINECFG_KNOB_CHOICES, descriptor, Desc.KNOB_CHOICE, 16)
            # Keep unknown knob IDs in the result. Exact matches must reject extra keys.
            knobs = {
                self.get(k, Attr.KNOB_CHOICE_KNOB_TYPE, Type.KNOB_TYPE): self.get(
                    k, Attr.KNOB_CHOICE_KNOB_VALUE
                )
                for k in choices
            }
            return engine_id, knobs
        finally:
            for p in reversed(self.descriptors):
                self.lib.cudnnBackendDestroyDescriptor(p)
            self.descriptors.clear()


@contextmanager
def convolution_scope(context_id=None):
    # Repeated layers in a single inference may have identical descriptors.
    # Never carry a selection over to another invocation or another device.
    try:
        q = Query(context_id) if torch.cuda.is_available() else None
    except (ImportError, AttributeError, RuntimeError, OSError, TypeError, ValueError):
        q = None
    token = _current.set(q)
    try:
        yield q
    finally:
        _current.reset(token)
        if q is not None:
            q.close()


# Global engine indices are observations for this ABI, not cuDNN enum members.
def tile_knobs(tile, tilek, stages, *, idx=0, spec=0):
    return {
        Knob.TILE_SIZE: tile,
        Knob.TILEK: tilek,
        Knob.STAGES: stages,
        Knob.IDX_MODE: idx,
        Knob.SPECFILT: spec,
    }


def _split_knobs(split, size):
    return {
        **tile_knobs(0, 1, 2),
        Knob.SPLIT_K_BUF: split,
        Knob.SPLIT_K_SLC: size,
        Knob.REDUCTION_MODE: 0,
    }


def interpret(engine, knobs, c, d, stride):
    """Translate only reductions covered by our compiled MMA kernels."""
    if c == 3 and d == 96 and stride == 1:
        if engine == 0 or (engine == 28 and knobs == {Knob.TILE_SIZE: 4, Knob.USE_TEX: 0}):
            return (1, 1)
        if engine == 22 and knobs.get(Knob.TILEK) in (0, 1):
            return (16, 1)
        return None
    if engine == 45 and (stride, c, d) in ((2, 96, 96), (-2, 192, 96)):
        return (32, 1)
    tile = knobs.get(Knob.TILEK)
    if (
        tile not in (0, 1)
        or knobs.get(Knob.REDUCTION_MODE, 0) != 0
        or knobs.get(Knob.SPECFILT, 0) not in (0, 2)
    ):
        return None
    if engine == 22:
        if c == 16:
            return (16, 1)
        group = 32 << tile
        if c % group or (d in (96, 192) and stride == 1 and group != 32):
            return None
        return (group, 1)
    # cuDNN may choose a second split-K configuration for the same
    # 128-channel partition. A 32-channel tile has a different K order.
    if engine == 23 and c == d == 384 and stride == 1 and knobs == _split_knobs(2, 128):
        return (64, 3)
    if engine == 23 and tile == 1 and d == 384 and knobs.get(Knob.SPLIT_K_BUF) == -1:
        size = knobs.get(Knob.SPLIT_K_SLC)
        if (c, stride, size) in ((384, 1, 192), (192, 1, 96)):
            return (64, 2)
        if c == 384 and size == 128 and stride in (1, 2):
            return (64, 3)
    return None


def _video_order(q, batch, h, width, stripe, c, d, stride):
    native = q.read(h, width, c, d, stride, batch=batch)
    engine, knobs = native
    # Additional exact descriptor matches seen on the Wan 2.1 video path.
    if (
        (stride, c, d) == (-2, 384, 192)
        and engine == 45
        and knobs == {Knob.TILE_SIZE: 1, Knob.KBLOCK: 4, Knob.STAGES: 2}
    ):
        return (64, 1)
    if (
        (stride, c, d) == (2, 96, 96)
        and native == (22, tile_knobs(0, 1, 2))
        and native == q.read(h, stripe, c, d, stride, batch=batch)
    ):
        # A final partial K tile needs the native op on the stripe.
        return (None, 1)
    return interpret(engine, knobs, c, d, stride)


def order(x, d, stride=1, *, full_width=None):
    """Use the native frame batch and width before video stripes or per-frame splits."""
    q = _current.get()
    if q is None or not q.accepts(x.device):
        return None
    h, w = x.shape[-2:]
    c = x.size(1)
    key = (h, w, c, d, stride)
    if full_width is not None:
        key = ("video", *key, full_width, x.size(0))
    if key not in q.orders:
        try:
            if full_width is None:
                q.orders[key] = interpret(*q.read(*key), c, d, stride)
            else:
                q.orders[key] = _video_order(q, x.size(0), h, full_width, w, c, d, stride)
        except (OSError, RuntimeError, AttributeError, ValueError):
            q.orders[key] = None
    return q.orders[key]


def same_spatial_plan(q, h, w, c):
    """Permit a layout change only when cuDNN predicts the same unsplit plan.

    Query once per distinct strip in this upsampler. Do not execute a probe,
    assume the last strip has the same halo, or keep a model or plan alive.
    """
    if q is None:
        return False
    key = (h, w, c)
    if key not in q.orders:
        try:
            native = q.read(h, w, c, c, -2)
            engine, knobs = native
            q.orders[("spatial", h, w, c)] = native
            q.orders[key] = bool(
                engine == 22
                and knobs.get(Knob.TILEK) in (0, 1)
                and knobs.get(Knob.REDUCTION_MODE, 0) == 0
                and native == q.read(h, w, c, c, -2, channels_last=True)
            )
        except (OSError, RuntimeError, AttributeError, ValueError, TypeError):
            q.orders[key] = False
    return q.orders[key]


def fold_parts(c, d, engine, knobs):
    """Recognize measured K orders only. A similar plan ID is insufficient."""
    if engine == 22 and c == d and c in (96, 192):
        if (
            knobs == tile_knobs(4, 0, 2)
            or (c == 96 and knobs == tile_knobs(3, 0, 2))
            or (c == 192 and knobs == tile_knobs(0, 0, 3, spec=2))
        ):
            return 1
        return None
    if engine != 23:
        return None
    if c == d == 288:
        candidates = ((10, 27, 5), (-1, 58, 5))
    elif (c, d) in ((576, 576), (576, 288), (1152, 576)):
        candidates = ((2, c // 3, 3),)
        if c == d:
            candidates += ((-1, c // 2, 2),)
    else:
        return None
    for split, size, parts in candidates:
        if knobs == _split_knobs(split, size):
            return parts
    return None


def same_fold(x, d, live):
    """Only retain this strip's descriptor answer until its enclosing block returns."""
    h, w = x.shape[-2:]
    c = x.size(1)
    if x.ndim != 5 or x.shape[:3] != (1, c, 1):
        return None
    key = ("fold", x.device, h, w, c, d)
    if key not in live:
        parts = None
        with convolution_scope() as q:
            try:
                if q is not None and q.accepts(x.device):
                    native = q.read(h, w, c, d, 1)
                    candidate = fold_parts(c, d, *native)
                    if candidate and native == q.read(h, w, c, d, 1, channels_last=True):
                        parts = candidate
            except (OSError, RuntimeError, AttributeError, ValueError, TypeError):
                pass
        live[key] = parts
    return live[key]
