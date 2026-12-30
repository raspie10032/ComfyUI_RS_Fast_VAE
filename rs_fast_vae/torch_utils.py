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
