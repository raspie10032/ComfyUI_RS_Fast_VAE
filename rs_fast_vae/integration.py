"""In-memory integration with unmodified ComfyUI 0.49.3.

The single-image I/O order follows comfy/sd.py at a75193d (ComfyUI contributors,
GPL-3.0). All other paths, including tiled retries, stay with the original methods.
"""

import hashlib
import logging
import os
import threading
from functools import wraps
from pathlib import Path

import comfy.model_management as mm
import comfy.model_prefetch as prefetch
import torch
from comfy import sd
from comfy.ldm.wan import vae as wan

from . import mode
from .wan.comfy import GEOMETRY, NativeWan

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
        if value.ndim != 4 or value.shape[3] != 3 or tuple(value.shape[1:3]) not in GEOMETRY:
            return False
    elif (
        value.ndim != 5
        or value.shape[1:3] != (16, 1)
        or (value.shape[3] * 8, value.shape[4] * 8) not in GEOMETRY
    ):
        return False
    return NativeWan._supported_host(vae.device, vae.vae_dtype)


def _encode(vae, pixels):
    model = vae.first_stage_model
    guard = model._rs_fast_vae
    x = vae.vae_encode_crop_pixels(pixels).movedim(-1, 1).unsqueeze(2)
    with mm.cuda_device_context(vae.device):
        required = vae.memory_used_encode(x.shape, vae.vae_dtype)
        mm.load_models_gpu([vae.patcher], memory_required=required, force_full_load=False)
        staged = guard.stage_pixels(vae, x)
        if staged is None:
            staged = vae.process_input(x).to(vae.vae_dtype).to(vae.device)
        output = guard.run(model, staged, "encode", model.encode)
        output = output.to(vae.output_device).to(dtype=vae.vae_output_dtype())
        # Keep the native contiguous output layout and storage ownership.
        samples = output.clone(memory_format=torch.contiguous_format)
    return vae.format_encoded(samples) if vae.format_encoded is not None else samples


def _decode(vae, samples):
    model = vae.first_stage_model
    with mm.cuda_device_context(vae.device):
        required = vae.memory_used_decode(samples.shape, vae.vae_dtype)
        with prefetch.pause_malloc_graph():
            mm.load_models_gpu([vae.patcher], memory_required=required, force_full_load=False)
        latent = samples.to(device=vae.device, dtype=vae.vae_dtype)
        decoded = model._rs_fast_vae.run(model, latent, "decode", model.decode)
        pixels = decoded.to(
            device=vae.output_device,
            dtype=vae.vae_output_dtype(),
            memory_format=torch.contiguous_format,
            copy=True,
        )
        del decoded
        vae.process_output(pixels)
    return pixels.movedim(1, -1)


def _invoke(vae, value, direction, method, original, compute):
    try:
        supported = _eligible(vae, value, direction, method)
    except (AttributeError, TypeError, ValueError, RuntimeError, ImportError):
        supported = False
    if supported:
        try:
            result = compute(vae, value)
        except Exception as exc:
            mm.raise_non_oom(exc)
            log.warning("RS Fast VAE ran out of memory. Retrying via native %s.", direction)
        else:
            if os.getenv("RS_FAST_VAE_LOG") == "1":
                log.info(
                    "RS Fast VAE %s %s", direction, dict(vae.first_stage_model._rs_fast_vae.stats)
                )
            return result
        # Drop the exception traceback, including its GPU allocations, before retry.
        mm.soft_empty_cache()
    return original(vae, value)


def install():
    VAE, Wan = sd.VAE, wan.WanVAE
    if getattr(VAE, "_rs_fast_vae_installed", False):
        return True
    init, encode, decode, move = VAE.__init__, VAE.encode, VAE.decode, Wan.to
    wan_encode, wan_decode = Wan.encode, Wan.decode
    if hasattr(Wan, "_encode_native") or hasattr(Wan, "_decode_native"):
        log.warning("RS Fast VAE inactive. Remove the legacy RS Codec Boost core patches first.")
        return False
    if not (
        _matches(sd, _SD, init, encode, decode)
        and _matches(wan, _WAN, Wan.__init__, wan_encode, wan_decode)
        and move is torch.nn.Module.to
    ):
        log.warning("RS Fast VAE inactive. Unexpected core revision or another VAE wrapper.")
        return False
    devices = [
        i
        for i in range(torch.cuda.device_count())
        if NativeWan._supported_host(torch.device("cuda", i), torch.bfloat16)
    ]
    if not devices:
        log.info("RS Fast VAE inactive. No supported GPU/runtime configuration.")
        return False

    @wraps(init)
    def initialize(self, sd=None, *args, **kwargs):
        # The original constructor still owns model detection and state loading.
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

    @wraps(encode)
    def encode_one(self, pixel_samples):
        return _invoke(self, pixel_samples, "encode", wan_encode, encode, _encode)

    @wraps(decode)
    def decode_one(self, samples_in, vae_options=None):
        if vae_options is not None:
            return decode(self, samples_in, vae_options)
        return _invoke(self, samples_in, "decode", wan_decode, decode, _decode)

    Wan.to = move_wan
    VAE.__init__, VAE.encode, VAE.decode = initialize, encode_one, decode_one
    VAE._rs_fast_vae_installed = True
    log.info("RS Fast VAE installed in memory on CUDA devices %s (%s).", devices, mode())
    return True
