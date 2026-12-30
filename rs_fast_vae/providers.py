"""Dispatch optional whole-call implementations without importing GPU libraries.

A selector returns None or Offer(run, saving_us) without executing tensor work.
The winning run(vae, tensor, counters) returns the final node tensor. Selectors are
registered at extension startup, never by model name, hash or benchmark result.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from threading import Lock

_registered: tuple[tuple[str, Callable], ...] = ()
_lock = Lock()


def register(name: str, select: Callable):
    if (
        not isinstance(name, str)
        or not name.strip()
        or name in {"native", "operators", "io"}
        or not callable(select)
    ):
        raise ValueError("Expected a name and callable selector")
    global _registered
    with _lock:
        if any(key == name for key, _ in _registered):
            raise ValueError(f"Duplicate provider {name}")
        _registered = (*_registered, (name, select))


@dataclass(frozen=True)
class Offer:
    """Net microseconds expected to be saved over native for this one call."""

    run: Callable
    saving_us: float


def choose(vae, tensor, direction):
    best = legacy = None
    for name, test in _registered:
        try:
            result = test(vae, tensor, direction)
            if isinstance(result, Offer):
                run, estimate = result.run, float(result.saving_us)
            elif callable(result):
                # A legacy provider can still run if there is no costed offer.
                if legacy is None or name < legacy[0]:
                    legacy = name, result, 1.0
                continue
            else:
                continue
            if not callable(run) or not isfinite(estimate) or estimate <= 0:
                continue
            if best is None or estimate > best[2] or (estimate == best[2] and name < best[0]):
                best = name, run, estimate
        except (
            AttributeError,
            TypeError,
            ValueError,
            RuntimeError,
            ImportError,
            OSError,
            OverflowError,
        ):
            continue
    return best or legacy


def select(vae, tensor, direction):
    best = choose(vae, tensor, direction)
    return None if best is None else best[1]


# Optional layer backends can also serve non-Comfy hosts. No provider is
# required for the ATen implementation. None means that the op was declined.
_normalizers: tuple[tuple[str, Callable], ...] = ()


def register_normalizer(name: str, run: Callable):
    """Register normalize(x, dim=1) * scale * gain.to(x) + 0, or return None.

    The implementation must preserve every rounding point and return fresh
    storage. Only trusted local code may register a backend.
    """
    if not isinstance(name, str) or not name.strip() or not callable(run):
        raise ValueError("Expected a name and callable normalizer")
    global _normalizers
    with _lock:
        if any(key == name for key, _ in _normalizers):
            raise ValueError(f"Duplicate normalizer {name}")
        _normalizers = (*_normalizers, (name, run))


def normalize(x, gain, scale):
    for _, run in _normalizers:
        try:
            out = run(x, gain, scale)
        except (ImportError, NotImplementedError, OSError):
            continue
        if out is None:
            continue
        if (
            type(out) is type(x)
            and out.shape == x.shape
            and out.dtype == x.dtype
            and out.device == x.device
            and out.layout == x.layout
            and out.untyped_storage() is not x.untyped_storage()
            and out.untyped_storage() is not gain.untyped_storage()
        ):
            return out
    return None


_activations: tuple[tuple[str, Callable], ...] = ()


def has_activation(device, dtype):
    for _, fn in _activations:
        try:
            supports = getattr(fn, "supports", None)
            if supports is None or supports(device, dtype):
                return True
        except (OSError, AttributeError, ValueError, TypeError, RuntimeError, ImportError):
            continue
    return False


def register_norm_silu(name: str, run: Callable):
    """Register a fused normalizer + SiLU. See normalize_silu for its contract."""
    if not isinstance(name, str) or not name.strip() or not callable(run):
        raise ValueError("Expected a name and callable backend")
    global _activations
    with _lock:
        if any(key == name for key, _ in _activations):
            raise ValueError(f"Duplicate activation backend {name}")
        _activations = (*_activations, (name, run))


def normalize_silu(x, gain, scale, logical_first):
    """Return a new channels-last tensor. logical_first means preserve the
    contiguous channels-first norm reduction despite the physical layout.
    Backends that cannot reproduce that reduction must decline with None.
    """
    import torch

    for _, run in _activations:
        try:
            out = run(x, gain, scale, logical_first)
        except (ImportError, NotImplementedError, OSError):
            continue
        if (
            type(out) is type(x)
            and out.shape == x.shape
            and out.device == x.device
            and out.dtype == x.dtype
            and out.layout == x.layout
            and out.is_contiguous(
                memory_format=torch.channels_last if x.ndim == 4 else torch.channels_last_3d
            )
            and out.untyped_storage() is not x.untyped_storage()
            and out.untyped_storage() is not gain.untyped_storage()
        ):
            return out
    return None


_pools: tuple[tuple[str, Callable], ...] = ()


def register_mean2x2(name, run):
    """Register a single-frame, four-plane mean, or return None to decline."""
    if not isinstance(name, str) or not name.strip() or not callable(run):
        raise ValueError("Expected a name and callable backend")
    global _pools
    with _lock:
        if any(key == name for key, _ in _pools):
            raise ValueError(f"Duplicate pooling backend {name}")
        _pools = (*_pools, (name, run))


def mean2x2(x):
    for _, run in _pools:
        try:
            y = run(x)
        except (ImportError, NotImplementedError, OSError):
            continue
        if (
            type(y) is type(x)
            and y.shape == (*x.shape[:3], x.size(3) // 2, x.size(4) // 2)
            and y.device == x.device
            and y.dtype == x.dtype
            and y.is_contiguous()
            and y.untyped_storage() is not x.untyped_storage()
        ):
            return y
    return None


_stores: tuple[tuple[str, Callable], ...] = ()


def register_residual_store(name, run):
    """Trusted kernels write out=add(x,skip) and return True or decline with False."""
    if not isinstance(name, str) or not name.strip() or not callable(run):
        raise ValueError("Expected a name and callable backend")
    global _stores
    with _lock:
        if any(key == name for key, _ in _stores):
            raise ValueError(f"Duplicate residual backend {name}")
        _stores = (*_stores, (name, run))


def store_residual(x, skip, out):
    for _, run in _stores:
        try:
            if run(x, skip, out) is True:
                return True
        except (ImportError, NotImplementedError, OSError):
            continue
    return False
