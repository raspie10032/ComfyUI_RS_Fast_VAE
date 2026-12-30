"""PyTorch-specific eligibility and equality. No global changes."""

import torch


def same_bits(x, y):
    return (
        x.dtype == y.dtype
        and x.device == y.device
        and x.shape == y.shape
        and torch.equal(
            x.contiguous().reshape(-1).view(torch.uint8),
            y.contiguous().reshape(-1).view(torch.uint8),
        )
    )


def encoder_input(vae, pixels):
    """Preserve ComfyUI's singleton strides, including on a native retry."""
    x = vae.vae_encode_crop_pixels(pixels).movedim(-1, 1)
    if vae.latent_dim == 3 and x.ndim < 5:
        # Swapping a one-frame axis for a one-item batch changes cuDNN's
        # layout selection even though the sizes and logical values agree.
        x = x.unsqueeze(2) if vae.not_video else x.movedim(1, 0).unsqueeze(0)
    return x
