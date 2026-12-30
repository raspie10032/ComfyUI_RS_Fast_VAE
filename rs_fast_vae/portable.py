"""Native ComfyUI image I/O adapter and operator dispatch.

Call order follows comfy/sd.py (ComfyUI contributors, GPL-3.0). The outer
adapter is independent of the optional CUDA implementation. It relies on the
image VAE API, not on a checkpoint, network class, GPU model or resolution.
"""

import hashlib
import inspect
import io
import logging
import os
import textwrap
import tokenize
from collections import Counter
from contextlib import nullcontext
from functools import wraps

import torch
from comfy import model_management as mm

from . import mode, operators, routing, video, workspace
from .torch_utils import encoder_input, same_bits

try:
    from comfy.model_prefetch import pause_malloc_graph
except ImportError:
    pause_malloc_graph = nullcontext

log = logging.getLogger("rs_fast_vae")


def compatible(cls):
    """Never overwrite a custom wrapper or assume the calling convention."""
    try:
        for method, args, required in (
            (cls.encode, ("self", "pixel_samples"), ("process_input", "memory_used_encode")),
            (cls.decode, ("self", "samples_in"), ("process_output", "memory_used_decode")),
        ):
            if (
                method.__module__ != cls.__module__
                or hasattr(method, "__wrapped__")
                or not set(required).issubset(method.__code__.co_names)
            ):
                return False
            params = tuple(inspect.signature(method).parameters)
            if params != args and not (method is cls.decode and params == args + ("vae_options",)):
                return False
        inspect.signature(mm.load_models_gpu).bind([], memory_required=0, force_full_load=False)
        return all(
            callable(getattr(mm, name, None))
            for name in ("load_models_gpu", "raise_non_oom", "soft_empty_cache")
        )
    except (AttributeError, TypeError, ValueError):
        return False


def _eligible(vae, value, direction, *, clip=False):
    model = vae.first_stage_model
    if not all(
        hasattr(vae, key)
        for key in (
            "device",
            "output_device",
            "vae_dtype",
            "disable_offload",
            "patcher",
        )
    ):
        return False
    if not all(
        callable(getattr(vae, key, None))
        for key in (
            "process_input" if direction == "encode" else "process_output",
            "memory_used_" + direction,
        )
    ):
        return False
    if (
        type(value) is not torch.Tensor
        or value.layout != torch.strided
        or not value.is_floating_point()
        or (value.shape[:1] != (1,) and not (clip and direction == "encode"))
        or not isinstance(model, torch.nn.Module)
        or model.training
        or vae.latent_dim not in (2, 3)
        # Exclude legacy four-channel image VAEs (SD 1.5 and SDXL).
        or vae.latent_channels <= 4
        or vae.output_channels not in (3, 4)
        or any(getattr(vae, "seamless_tiling", ()))
        or getattr(vae, "extra_1d_channel", None) is not None
        or value.device.type == "meta"
        or any(k in vars(vae) for k in ("seamless_pad", "seamless_crop"))
        or not callable(getattr(model, direction, None))
        or direction in vars(model)
        or getattr(getattr(model, "regularization", None), "sample", False) is True
        or getattr(model, "stateful", False) is True
        or not callable(getattr(vae, "vae_output_dtype", None))
        or not callable(getattr(vae, "throw_exception_if_invalid", None))
        or getattr(model, "_rs_codec", None) is not None
        or torch.is_grad_enabled()
        or getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)()
    ):
        return False
    # Decline the call before binding any operators on older Torch builds.
    # The host wrapper catches unsupported per-device autocast APIs here.
    torch.is_autocast_enabled(vae.device.type)
    if vae.device.type == "cuda" and not torch.version.hip:
        torch.cuda.get_allocator_backend()
    if direction == "encode":
        if (
            (vae.latent_dim == 3 and not hasattr(vae, "not_video"))
            or value.ndim != 4
            or value.size(-1) not in (3, 4)
            or not callable(getattr(vae, "vae_encode_crop_pixels", None))
        ):
            return False
    elif (
        value.ndim != vae.latent_dim + 2
        or value.size(1) != vae.latent_channels
        or (value.ndim == 5 and value.size(2) != 1 and not clip)
    ):
        return False
    patcher = vae.patcher
    if getattr(patcher, "model", None) is not model or any(
        getattr(patcher, k, None)
        for k in (
            "patches",
            "object_patches",
            "hook_patches",
            "forced_hooks",
            "weight_wrapper_patches",
            "injections",
            "attachments",
        )
    ):
        return False
    if any(any(getattr(patcher, k, {}).values()) for k in ("wrappers", "callbacks")):
        return False
    return True


# Only the copy elision in _compute relies on the complete host method.
# If the host changes, run it unchanged with the same operator optimizations.
def _method_digest(src):
    ignore = {tokenize.COMMENT, tokenize.NL, tokenize.ENDMARKER}
    tokens = tokenize.generate_tokens(io.StringIO(textwrap.dedent(src)).readline)
    body = [
        t.string if t.type != tokenize.INDENT else "<INDENT>"
        for t in tokens
        if t.type not in ignore
    ]
    return hashlib.sha256(repr(body).encode()).hexdigest()


def _can_elide_copy(fn, direction):
    known = {
        "encode": "51f825fa72cda9fb4e204d9ebdef3f9b608638c4c8285a7ebb6a3cbb1e4b43bd",
        "decode": "6a22c0e6dedae084263938d0dc05dbb9dd6fe464a1d4e7b3f9fa3c847b2a1f41",
    }
    try:
        return _method_digest(inspect.getsource(fn)) == known[direction]
    except (OSError, TypeError, ValueError, SyntaxError, tokenize.TokenError):
        return False


def _host_managed(vae, direction):
    model = vae.first_stage_model
    return bool(
        getattr(vae, "handles_tiling", False)
        or getattr(model, "comfy_has_chunked_io", False)
        or (direction == "decode" and getattr(model, "comfy_decode_estimate_is_reliable", False))
    )


def _encode_output(raw, device, dtype, stats):
    # Preserve the device of the dtype conversion. A transfer or cast already
    # returns new storage, so avoid the redundant assignment into torch.empty.
    moved = raw.to(device)
    out = moved.to(dtype=dtype)
    if out is raw:
        # Native caller owns a fresh tensor even if the model returned a view.
        return raw.clone(memory_format=torch.contiguous_format)
    if out.is_contiguous():
        stats["output_copies_avoided"] += 1
    return out.contiguous()


def _decode_output(raw, device, dtype, stats):
    # Match the native contiguous destination in a single owned copy.
    out = raw.to(device=device, dtype=dtype, copy=True, memory_format=torch.contiguous_format)
    stats["output_copies_avoided"] += 1
    return out


def _compute(vae, value, direction, stats, layers, plan=None):
    encode = direction == "encode"
    vae.throw_exception_if_invalid()
    x = encoder_input(vae, value) if encode else value
    model = vae.first_stage_model
    ctx = getattr(mm, "cuda_device_context", None)
    with ctx(vae.device) if ctx is not None else nullcontext():
        estimate = vae.memory_used_encode if encode else vae.memory_used_decode
        required = estimate(x.shape, vae.vae_dtype)
        required = workspace.budget(
            vae, x, encode, required, stats, video=plan, operators=bool(layers)
        )
        with nullcontext() if encode else pause_malloc_graph():
            mm.load_models_gpu(
                [vae.patcher], memory_required=required, force_full_load=vae.disable_offload
            )
        with (
            operators.active(model, stats, layers) if layers else nullcontext(),
            video.private(vae, direction, plan) if plan else nullcontext(model) as model,
        ):
            stream = plan and plan.mode == "stream"
            join = plan and plan.mode == "join"
            if encode:
                pixels = vae.process_input(x).to(vae.vae_dtype)
                if stream:
                    raw = model.encode(pixels, device=vae.device)
                else:
                    pixels = pixels.to(vae.device)
                    raw = (
                        video.join(model, pixels, direction, plan.family)
                        if join
                        else model.encode(pixels)
                    )
                out = _encode_output(raw, vae.output_device, vae.vae_output_dtype(), stats)
            else:
                z = x.to(device=vae.device, dtype=vae.vae_dtype)
                if stream:
                    with pause_malloc_graph():
                        out = torch.empty(
                            model.decode_output_shape(z.shape),
                            device=vae.output_device,
                            dtype=vae.vae_output_dtype(),
                        )
                    model.decode(z, output_buffer=out)
                else:
                    raw = video.join(model, z, direction, plan.family) if join else model.decode(z)
                    with pause_malloc_graph():
                        out = _decode_output(raw, vae.output_device, vae.vae_output_dtype(), stats)
                    del raw
                vae.process_output(out)
    if encode:
        return vae.format_encoded(out) if getattr(vae, "format_encoded", None) is not None else out
    return out.movedim(1, -1)


def _note(vae, direction, stats):
    vae._rs_last_call = dict(stats)
    if os.getenv("RS_FAST_VAE_LOG") == "1":
        log.info("RS Fast VAE %s %s", direction, vae._rs_last_call)


def _verify_context(device):
    # The reference must see the same random stream as the candidate. CPU state
    # is included by fork_rng. Never initialize other GPUs just for verification.
    device = torch.device(device)
    if device.type == "cpu":
        return torch.random.fork_rng(devices=[])
    backend = getattr(torch, device.type, None)
    if not all(
        callable(getattr(backend, name, None)) for name in ("get_rng_state", "set_rng_state")
    ):
        return None
    return torch.random.fork_rng(devices=[device], device_type=device.type)


def install(cls):
    if getattr(cls, "_rs_fast_vae_installed", False):
        return True
    enabled = operators.install(mm)

    def wrap(original, direction):
        elide = _can_elide_copy(original, direction)

        @wraps(original)
        def call(self, *args, **kwargs):
            setting = mode()
            if type(self) is cls:
                self._rs_selected_route = "bypass"
            if (
                type(self) is not cls
                or len(args) != 1
                or kwargs
                or setting not in ("auto", "single", "portable", "strict")
            ):
                if type(self) is cls:
                    _note(self, direction, {"bypass": 1})
                return original(self, *args, **kwargs)
            value = args[0]
            stats = Counter()
            plan = None
            try:
                clip = type(value) is torch.Tensor and (
                    (direction == "encode" and value.ndim == 4 and value.size(0) > 1)
                    or (direction == "decode" and value.ndim == 5 and value.size(2) > 1)
                )
                ok = _eligible(self, value, direction, clip=clip)
                if ok and clip:
                    if elide and not _host_managed(self, direction):
                        plan = video.select(self, value, direction, setting == "portable")
                    ok = plan is not None
                if ok:
                    layers = tuple(self.first_stage_model.modules())
                    ok = bool(layers) and operators.safe_layers(self.first_stage_model, layers)
                rng = _verify_context(self.device) if ok and setting == "strict" else nullcontext()
            except (TypeError, ValueError, AttributeError, RuntimeError, ImportError, KeyError):
                ok = False
            if not ok or rng is None:
                _note(self, direction, {"bypass": 1})
                return original(self, value)
            managed = not elide or _host_managed(self, direction)
            try:
                choice = (
                    routing.Decision(f"video-{plan.family}-{plan.mode}", 0)
                    if plan
                    else routing.decide(
                        self, value, direction, layers, managed, portable=setting == "portable"
                    )
                )
            except (TypeError, ValueError, RuntimeError, AttributeError, OSError, OverflowError):
                choice = routing.Decision("native", 0)
            self._rs_selected_route = choice.name
            if os.getenv("RS_FAST_VAE_LOG") == "1":
                log.info(
                    "RS Fast VAE routing %s selected %s estimated_saving_us=%.1f",
                    direction,
                    choice.name,
                    choice.saving_us,
                )
            compute = choice.run
            if compute is None and choice.name == "native":
                _note(self, direction, {"native": 1, **({"host_io": 1} if managed else {})})
                return original(self, value)
            try:
                with rng:
                    if plan:
                        out = _compute(self, value, direction, stats, None, plan)
                        stats[choice.name] = 1
                    elif managed:
                        # Respect streaming outputs, buffer ownership and adaptive tiling.
                        # Only the operations inside the native call may be optimized.
                        with operators.active(self.first_stage_model, stats, layers):
                            out = original(self, value)
                        stats["portable" if stats else "native"] = 1
                        stats["host_io"] = 1
                    elif compute is None:
                        out = _compute(
                            self,
                            value,
                            direction,
                            stats,
                            layers if choice.name == "operators" else None,
                        )
                        stats["portable" if stats else "native"] = 1
                    else:
                        out = compute(self, value, stats)
            except video.Decline as exc:
                log.info("Video fast path declined (%s). Retrying native %s.", exc, direction)
                retry = "video_declined"
            except Exception as exc:
                mm.raise_non_oom(exc)
                retry = "oom"
                log.warning("RS Fast VAE out of memory, retrying native %s.", direction)
            else:
                if setting == "strict":
                    # Let the reference run with its normal free VRAM, even when
                    # a host keeps outputs on the accelerator.
                    candidate_device = out.device
                    candidate = out.detach().cpu()
                    del out
                    ref = original(self, value)
                    stats["checks"] += 1
                    if candidate_device != ref.device or not same_bits(
                        candidate, ref.detach().cpu()
                    ):
                        stats["mismatch"] += 1
                        log.error("RS Fast VAE %s output differs from native.", direction)
                    out = ref
                _note(self, direction, stats)
                return out
            # Exception frames must have released their tensors before retry.
            if retry == "oom":
                mm.soft_empty_cache()
            self._rs_selected_route = "native"
            _note(self, direction, {retry: 1})
            return original(self, value)

        return call

    cls.encode, cls.decode = wrap(cls.encode, "encode"), wrap(cls.decode, "decode")
    cls._rs_fast_vae_installed = True
    log.info("RS Fast VAE installed in memory. Portable I/O, operators %s.", enabled)
    return True
