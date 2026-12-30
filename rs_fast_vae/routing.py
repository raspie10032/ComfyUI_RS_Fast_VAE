"""One-call cost model. Estimates choose a route, never enter the benchmark score."""

from dataclasses import dataclass
from typing import Callable

import torch

from . import providers


@dataclass(frozen=True)
class Decision:
    name: str
    saving_us: float
    run: Callable | None = None


# Coarse scheduling priors, in bytes per microsecond. Ordering is approximate.
# No probing kernels, image/model fingerprints or previous queue measurements.
_HOST = 32_000
_DEVICE = 400_000
_LINK = 20_000


def _ratio(vae, direction):
    attr = "downscale_ratio" if direction == "encode" else "upscale_ratio"
    r = getattr(vae, attr, 1)
    if isinstance(r, (tuple, list)) and r:
        r = r[-1]
    return r if type(r) is int and r > 0 else 1


def pixels(vae, x, direction):
    if direction == "encode":
        return x.size(1) * x.size(2)
    return x.size(-1) * x.size(-2) * _ratio(vae, direction) ** 2


def _io_us(vae, area, direction):
    # Native materializes a second output buffer. A decode always owns the
    # intermediate. Encode can donate it only after a transfer or cast.
    dtype = vae.vae_output_dtype()
    if not isinstance(dtype, torch.dtype):
        return 0.0
    if direction == "decode":
        elements = area * vae.output_channels
    else:
        elements = area * vae.latent_channels // _ratio(vae, direction) ** 2
        if vae.output_device == vae.device and vae.vae_dtype == dtype:
            return 0.0
    bw = _HOST if vae.output_device.type == "cpu" else _DEVICE
    return 2 * elements * dtype.itemsize / bw


def _branch(layers, direction):
    # Cost hint only. Never use branch names as an eligibility requirement.
    model = layers[0]
    opposite = "decoder" if direction == "encode" else "encoder"
    other = model._modules.get(opposite)
    if other is None or other is model:
        return layers
    unused = {id(m) for m in other.modules()}
    return (m for m in layers if id(m) not in unused)


def _work(vae, layers, direction, area):
    """Count plausible fusions and single-frame transfer savings before binding."""
    target = vae.device.type
    fusion = providers.has_activation(vae.device, vae.vae_dtype)
    widths = []
    omitted = 0
    plain = 0
    strips = 0
    if not fusion and target == "cpu" and area * len(layers) * 4 / _HOST < 650:
        # No cross-device transfer or hardware fusion to pay for analysis.
        return 0
    for layer in _branch(layers, direction):
        if target != "cpu" and getattr(layer, "fused_norm", False) is True:
            fn = getattr(type(layer), "forward", None)
            # The guarded strip adapter retains __wrapped__.
            code = getattr(getattr(fn, "__wrapped__", fn), "__code__", None)
            if code and "strip_conv" in code.co_names:
                strips += 1
        if type(layer) is torch.nn.Sequential:
            prev = None
            for m in layer._modules.values():
                if (
                    type(m) in (torch.nn.SiLU, torch.nn.ReLU)
                    and not m.inplace
                    and prev is not None
                ):
                    fn = getattr(type(prev), "forward", None)
                    code = getattr(fn, "__code__", None)
                    if (
                        fusion
                        and type(m) is torch.nn.SiLU
                        and code
                        and "normalize" in code.co_names
                    ):
                        weight = next(iter(prev._parameters.values()), None)
                        if weight is not None:
                            widths.append(weight.numel())
                    elif type(prev) in (torch.nn.GroupNorm, torch.nn.LayerNorm):
                        plain += 1
                prev = m
        if target != "cpu" and isinstance(layer, torch.nn.Conv3d):
            weight = layer._parameters.get("weight")
            if (
                type(weight) is torch.nn.Parameter
                and weight.ndim == 5
                and weight.size(2) > 1
                and weight.device.type == "cpu"
                and getattr(layer, "_v_signature", None) is None
                and not hasattr(layer, "_prefetch")
                and getattr(weight.untyped_storage(), "_comfy_tensor_mmap_refs", None)
            ):
                code = getattr(type(layer).forward, "__code__", None)
                if code and "causal_zero" in code.co_consts:
                    omitted += (
                        weight.numel() - weight.numel() // weight.size(2)
                    ) * weight.element_size()
    # Approximate four fewer BF16 round trips. This is a scheduling hint.
    bw = _HOST if target == "cpu" else _DEVICE
    # A channel count that doubles at a downsample corresponds to a
    # quarter of the original area. Avoid billing deep layers at full size.
    base = min(widths, default=0)
    channels = sum(base * base / max(w, 1) for w in widths)
    fusion_us = area * channels * 16 / bw
    # One potential copy per residual block, capped at the strip budget.
    # This is only an estimate. The adapter checks actual buffer ownership.
    strip_bytes = min(area * 32, 2**24) * 2 * vae.vae_dtype.itemsize
    plain_us = (area * plain * 4 + strips * strip_bytes) / bw
    # A strided CPU gather still reads the original storage.
    transfer_us = omitted * max(0, 1 / _LINK - 1 / _HOST)
    return fusion_us + plain_us + transfer_us - (650 + 2 * len(layers))


def decide(vae, value, direction, layers, managed, portable=False):
    """Only called after host and model safety checks. Native wins a zero bid."""
    if portable:
        return Decision("operators", 0)
    area = pixels(vae, value, direction)
    best = Decision("native", 0)
    io = 0 if managed else _io_us(vae, area, direction)
    # Preparing the alternate I/O path has fixed costs even for small tensors.
    if not managed and len(layers) > 1:
        io -= 120
    if not managed:
        if io > 0:
            best = Decision("io", io)
        offer = providers.choose(vae, value, direction)
        if offer is not None:
            name, run, estimate = offer
            if estimate > best.saving_us:
                best = Decision(name, estimate, run)
    # A leaf has no sequence to fuse.
    gain = _work(vae, layers, direction, area) if len(layers) > 1 else 0
    if gain > 0 and gain + io > best.saving_us:
        best = Decision("operators", gain + io)
    # A single leaf with no subgraph can still use the direct I/O adapter.
    # Do not force a rewriting pass or run the leaf twice.
    if len(layers) == 1 and not managed and best.name == "native":
        return Decision("io", 0)
    return best
