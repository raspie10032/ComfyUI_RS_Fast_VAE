"""ComfyUI entry point. No replacement nodes or workflow edits required."""

import logging

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

try:
    from .rs_fast_vae import install

    install()
except Exception:
    logging.getLogger("rs_fast_vae").exception(
        "RS Fast VAE could not initialize. Continuing with the existing VAE implementation."
    )
