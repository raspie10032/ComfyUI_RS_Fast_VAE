"""RS Fast VAE for ComfyUI."""

import logging
import os

__version__ = "0.1.0"


def mode():
    return os.getenv("RS_FAST_VAE", "auto").strip().lower()


def install():
    """Install once, only after checking the native ABI and CUDA dependencies."""
    log = logging.getLogger("rs_fast_vae")
    if mode() not in {"auto", "single", "strict"}:
        log.info("RS Fast VAE disabled by environment.")
        return False
    try:
        import comfyui_version
        import torch

        if comfyui_version.__version__ != "0.49.3" or torch.__version__ != "2.14.0+cu130":
            log.warning(
                "RS Fast VAE inactive on ComfyUI %s / PyTorch %s. Using native VAE.",
                comfyui_version.__version__,
                torch.__version__,
            )
            return False
        if not torch.cuda.is_available() or torch.version.hip:
            log.info("RS Fast VAE requires CUDA. Using native VAE.")
            return False
        from cuda.bindings import driver  # noqa: F401

        from . import integration
    except (ImportError, OSError) as exc:
        log.warning("RS Fast VAE inactive (%s). Using native VAE.", exc)
        return False
    return integration.install()
