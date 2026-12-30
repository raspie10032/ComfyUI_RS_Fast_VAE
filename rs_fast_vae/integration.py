"""In-memory integration with unmodified ComfyUI 0.49.3.

The single-image I/O order follows comfy/sd.py at a75193d (ComfyUI contributors,
GPL-3.0). All other paths, including tiled retries, stay with the original methods.
"""

import hashlib
import logging
import threading
from functools import wraps
from pathlib import Path

import comfy.model_management as mm
import comfy.model_prefetch as prefetch
import torch
from comfy import sd
from comfy.ldm.wan import vae as wan

from . import mode, providers
from .torch_utils import encoder_input
from .wan.comfy import NativeWan, _valid_grid

log = logging.getLogger("rs_fast_vae")
_loading = threading.local()
_SD = "d7536198e4a774b8f1e8683e81052e8b55c4b9165ff55749c00b3207596394b4"
_WAN = "b18fdd6d95d9c7093fbc8f2c831dfb36322aa1951c2dd17d32733dac53d689e4"


def _matches(module, digest, *methods):
    source = Path(module.__file__)
    raw = source.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest() == digest and all(
        getattr(f, "__module__", None) == module.__name__
        and not hasattr(f, "__wrapped__")
        and Path(f.__code__.co_filename).resolve() == source.resolve()
        for f in methods
    )


def _eligible(vae, value, direction, method):
    model = getattr(vae, "first_stage_model", None)
    if (
        type(vae) is not sd.VAE
        or type(model) is not wan.WanVAE
        or not isinstance(getattr(model, "_rs_fast_vae", None), NativeWan)
        or getattr(type(model), direction) is not method
        or direction in vars(model)
        or not isinstance(value, torch.Tensor)
        or value.shape[:1] != (1,)
        or getattr(vae, "_rs_pixel_transform", None) is not vae.process_input
        or getattr(vae, "_rs_output_transform", None) is not vae.process_output
        or any(vae.seamless_tiling)
        or vae.output_device.type != "cpu"
        or vae.latent_dim != 3
        or vae.latent_channels != 16
        or vae.output_channels != 3
        or vae.conv_out_channels != 3
        or vae.disable_offload
        or vae.handles_tiling
        or getattr(model, "comfy_has_chunked_io", False)
        or getattr(model, "comfy_decode_estimate_is_reliable", False)
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or mode() not in {"auto", "single", "strict"}
    ):
        return False
    if direction == "encode":
        if value.ndim != 4 or value.shape[3] != 3 or not vae.crop_input:
            return False
    elif value.ndim != 5 or value.shape[1:3] != (16, 1):
        return False
    return NativeWan._supported_host(vae.device, vae.vae_dtype)


def _encode(vae, pixels):
    model = vae.first_stage_model
    guard = model._rs_fast_vae
    x = encoder_input(vae, pixels)
    with mm.cuda_device_context(vae.device):
        required = vae.memory_used_encode(x.shape, vae.vae_dtype)
        mm.load_models_gpu([vae.patcher], memory_required=required, force_full_load=False)
        staged = guard.stage_pixels(vae, x)
        if staged is None:
            staged = vae.process_input(x).to(vae.vae_dtype).to(vae.device)
        output = guard.run(model, staged, "encode", model.encode, outer_check=True)
        # This path only runs with CPU output. A device copy already gives
        # the caller fresh storage. Keep the native cast on the destination.
        moved = output.to(vae.output_device)
        samples = moved.to(dtype=vae.vae_output_dtype())
        if samples is output:
            samples = output.clone(memory_format=torch.contiguous_format)
        else:
            samples = samples.contiguous()
    return vae.format_encoded(samples) if vae.format_encoded is not None else samples


def _decode(vae, samples):
    model = vae.first_stage_model
    with mm.cuda_device_context(vae.device):
        required = vae.memory_used_decode(samples.shape, vae.vae_dtype)
        with prefetch.pause_malloc_graph():
            mm.load_models_gpu([vae.patcher], memory_required=required, force_full_load=False)
        latent = samples.to(device=vae.device, dtype=vae.vae_dtype)
        decoded = model._rs_fast_vae.run(model, latent, "decode", model.decode, outer_check=True)
        pixels = decoded.to(
            device=vae.output_device,
            dtype=vae.vae_output_dtype(),
            memory_format=torch.contiguous_format,
            copy=True,
        )
        del decoded
        vae.process_output(pixels)
    return pixels.movedim(1, -1)


def prepare(original_encode, original_decode):
    VAE, Wan = sd.VAE, wan.WanVAE
    init, encode, decode, move = VAE.__init__, original_encode, original_decode, Wan.to
    wan_encode, wan_decode = Wan.encode, Wan.decode
    if hasattr(Wan, "_encode_native") or hasattr(Wan, "_decode_native"):
        log.warning(
            "RS Fast VAE optional Wan kernels disabled. Remove the legacy RS Codec Boost core patches first."
        )
        return None
    if not (
        _matches(sd, _SD, init, encode, decode)
        and _matches(wan, _WAN, Wan.__init__, wan_encode, wan_decode)
        and move is torch.nn.Module.to
    ):
        log.warning(
            "RS Fast VAE optional Wan kernels disabled. Unexpected core revision or another VAE wrapper."
        )
        return None
    devices = [
        i
        for i in range(torch.cuda.device_count())
        if NativeWan._supported_host(torch.device("cuda", i), torch.bfloat16)
    ]
    if not devices:
        log.info(
            "RS Fast VAE optional Wan kernels disabled. No supported GPU/runtime configuration."
        )
        return None

    @wraps(init)
    def initialize(self, sd=None, *args, **kwargs):
        # The original constructor still owns model detection and state loading.
        if type(self) is not VAE or mode() not in ("single", "auto", "strict"):
            return init(self, sd, *args, **kwargs)
        previous = getattr(_loading, "current", None)
        _loading.current = (self, sd)
        try:
            init(self, sd, *args, **kwargs)
        finally:
            _loading.current = previous
        model = getattr(self, "first_stage_model", None)
        if type(model) is Wan and not hasattr(model, "_rs_codec"):
            model._rs_fast_vae = NativeWan()
            self._rs_pixel_transform = self.process_input
            self._rs_output_transform = self.process_output

    @wraps(move)
    def move_wan(model, *args, **kwargs):
        # Only intercept the first dtype cast during the stock constructor.
        current = getattr(_loading, "current", None)
        if current is not None and type(model) is Wan and len(args) == 1 and not kwargs:
            owner, state = current
            if (
                getattr(owner, "first_stage_model", None) is model
                and not hasattr(owner, "patcher")
                and not owner.disable_offload
                and args[0] is getattr(owner, "vae_dtype", None)
                and isinstance(state, dict)
                and all(
                    type(state.get(key)) is torch.Tensor and state[key].shape == tensor.shape
                    for key, tensor in model.named_parameters()
                )
                and "decoder.middle.0.residual.0.gamma" in state
                and "decoder.up_blocks.0.resnets.0.norm1.weight" not in state
            ):
                NativeWan().prepare_placeholders(model, state, owner.vae_dtype, owner.device)
        return move(model, *args, **kwargs)

    def select(vae, value, direction):
        method = wan_encode if direction == "encode" else wan_decode
        if not _eligible(vae, value, direction, method):
            return None

        def run(owner, x, stats):
            guard = owner.first_stage_model._rs_fast_vae
            before = guard.stats.copy()
            out = (_encode if direction == "encode" else _decode)(owner, x)
            stats.update(guard.stats - before)
            return out

        # One frame, three spatial stages. The live-plane path can avoid
        # transferring two of three temporal taps, plus full-size intermediates.
        # Price only a viable grid. The common path remains available for
        # a provider-specific index limit or a non-integral native crop.
        if direction == "encode":
            h, w = (length // 8 * 8 for length in value.shape[1:3])
        else:
            h, w = value.size(-2) * 8, value.size(-1) * 8
        if not _valid_grid(h, w):
            return None
        area = h * w
        channels = vae.first_stage_model.dim
        # Estimate across all levels, not just the first feature map.
        # This folds in the extra 3x3 + activation fusions and attention.
        spatial_us = area * channels * (240 if direction == "encode" else 352) / 400_000
        return providers.Offer(run, spatial_us + 4200)

    # The common adapter is already installed. Undo both optional changes on failure.
    inherited = "to" not in vars(Wan)
    try:
        Wan.to = move_wan
        VAE.__init__ = initialize
        providers.register("wan-cuda", select)
    except Exception:
        VAE.__init__ = init
        if inherited:
            del Wan.to
        else:
            Wan.to = move
        raise
    log.info("RS Fast VAE optional Wan CUDA kernels on devices %s.", devices)
    return select
