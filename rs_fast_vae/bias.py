"""Single-consumer BF16 bias handoff on a matched, hook-free expression."""

from contextvars import ContextVar

import torch

_request = ContextVar("rs_vae_bias", default=None)


def call(layer, x):
    """Run the module normally and let the guarded Comfy cast wrapper opt in."""
    state = [layer]
    token = _request.set(state)
    try:
        y = layer(x)
        if len(state) == 1:
            return y, None
        if state[1] is not y:
            raise RuntimeError("Convolution output was intercepted")
        return y, state[2]
    finally:
        _request.reset(token)
        state.clear()


def take(layer, x, b):
    state = _request.get()
    if (
        not state
        or len(state) != 1
        or state[0] is not layer
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or torch.version.hip
        or b is None
        or b.dtype != x.dtype
        or b.device != x.device
        or b.shape != (layer.out_channels,)
        or not b.is_contiguous()
        or b.is_neg()
        or torch.__version__ != "2.14.0+cu130"
        or not torch.backends.cudnn.enabled
        or torch.backends.cudnn.version() != 92400
        or "_conv_forward" in vars(layer)
        or x.is_neg()
        or layer.kernel_size[-2:] != (3, 3)
        or not x.is_contiguous(
            memory_format=torch.channels_last if x.ndim == 4 else torch.channels_last_3d
        )
        or x.size(0) != 1
        or not 0 < x.numel() < 2**30
    ):
        return None
    return state


def restore(x, b):
    if b is not None:
        x.add_(b.view(1, -1, *([1] * (x.ndim - 2))))
    return x
