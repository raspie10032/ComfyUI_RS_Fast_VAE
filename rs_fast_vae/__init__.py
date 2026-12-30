"""RS Fast VAE for ComfyUI. Hardware-specific extensions are optional."""

import logging
import os

from .providers import (
    Offer,
    register_mean2x2,
    register_norm_silu,
    register_normalizer,
    register_residual_store,
)
from .providers import register as register_provider

__all__ = [
    "Offer",
    "install",
    "mode",
    "register_provider",
    "operator_scope",
    "register_normalizer",
    "register_norm_silu",
    "register_mean2x2",
    "register_residual_store",
]

__version__ = "0.2.1"


def mode():
    return os.getenv("RS_FAST_VAE", "auto").strip().lower()


def operator_scope(model):
    """Opt in for one inference call on a plain PyTorch model, without ComfyUI."""
    from .operators import operator_scope as scope

    return scope(model)


def install():
    log = logging.getLogger("rs_fast_vae")
    if mode() not in {"auto", "single", "portable", "strict"}:
        log.info("RS Fast VAE disabled by environment.")
        return False
    try:
        from comfy import sd

        from . import portable
    except (ImportError, OSError) as exc:
        log.warning("RS Fast VAE inactive (%s). Using native VAE.", exc)
        return False
    if getattr(sd.VAE, "_rs_fast_vae_installed", False):
        return True
    if not portable.compatible(sd.VAE):
        log.warning("RS Fast VAE inactive. Existing wrapper or incompatible VAE API.")
        return False

    # Keep a single entry point. A missing ABI or binary disables just this provider.
    encode, decode = sd.VAE.encode, sd.VAE.decode
    if not portable.install(sd.VAE):
        return False
    if mode() != "portable":
        try:
            import torch

            if not torch.cuda.is_available() or torch.version.hip:
                return True
            from cuda.bindings import driver

            if not callable(getattr(driver, "cuCtxGetId", None)):
                raise ImportError("cuCtxGetId unavailable")
        except Exception as exc:
            log.info("RS Fast VAE optional CUDA backends skipped (%s).", exc)
            return True

        _optional("normalization module", _install_norm)
        _optional("Wan CUDA", _install_wan, encode, decode)
        _optional("point projection", _install_point)
    return True


def _optional(name, install_fn, *args):
    """Each optional registration is independent. Keep the common adapter installed."""
    try:
        install_fn(*args)
    except Exception as exc:
        logging.getLogger("rs_fast_vae").warning(
            "RS Fast VAE could not register %s (%s).", name, exc
        )


def _install_norm():
    from .norm import mean2x2, move_planes, norm_silu, try_norm

    for register, fn in (
        (register_normalizer, try_norm),
        (register_norm_silu, norm_silu),
        (register_mean2x2, mean2x2),
        (register_residual_store, move_planes),
    ):
        _optional(fn.__name__, register, "bf16-cuda", fn)


def _install_wan(encode, decode):
    from . import integration

    integration.prepare(encode, decode)


def _install_point():
    import torch
    from comfy import ops

    from . import operators
    from .point import narrow_output, project

    conv3 = ops.disable_weight_init.Conv3d._conv_forward
    if (
        conv3.__module__ == "comfy.ops"
        and not hasattr(conv3, "__wrapped__")
        and not getattr(ops, "NVIDIA_MEMORY_CONV_BUG_WORKAROUND", True)
        and torch.nn.Conv2d._conv_forward.__module__ == "torch.nn.modules.conv"
    ):
        operators.register_point(project, narrow_output, torch.nn.Conv2d._conv_forward, conv3)
