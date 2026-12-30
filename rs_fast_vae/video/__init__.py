"""Multi-frame adapters. Keep dispatch and private model views free of GPU imports."""

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass

import torch

from ..compat import ContextUnavailable, method_matches


class Decline(Exception):
    """Retry the unmodified host with the original memory estimate."""


def require(ok):
    if not ok:
        raise Decline("unsupported video layout")


@dataclass(frozen=True)
class Plan:
    family: str
    mode: str
    # Upper observed working set, rounded up (MiB). Do not include board totals.
    mib: int = 0
    pixel_width: int = 0


# Only the layout-changing paths depend on these measurements. Never infer
# parity of a split from equal area, reversed axes or a neighbouring frame count.
# Wan 2.1: allocation rounded up. Wan 2.2 and carried: allocator reservation.
_MEASURED = {
    "wan21": {
        (21, 256, 448): ("bands", 299, 440),
        (81, 256, 448): ("bands", 417, 638),
        (17, 480, 832): ("bands", 888, 1426),
        (81, 480, 832): ("stream", 766, 1229),
        (9, 720, 1280): ("bands", 1890, 3025),
        (81, 720, 1280): ("stream", 1738, 2782),
    },
    "wan22": {
        (81, 256, 448): ("fast", 544, 1216),
        (13, 480, 832): ("middle", 1376, 3808),
        (81, 480, 832): ("middle", 1792, 3808),
        (9, 720, 1280): ("half", 3104, 7168),
        (81, 720, 1280): ("half", 4192, 7520),
    },
    "carried": {
        (81, 256, 448): ("fast", 1792, 3328),
        (13, 480, 832): ("fast", 5696, 10432),
        (81, 480, 832): ("fast", 5856, 11552),
    },
}


def choose(family, task, dims, kernels):
    if kernels and (row := _MEASURED.get(family, {}).get(dims)):
        variant, enc, dec = row
        if task == "encode" and family == "wan22":
            variant = "fast"
        return Plan(family, variant, enc if task == "encode" else dec, dims[2])
    if family == "wan22" or (family == "wan21" and task == "encode"):
        return Plan(family, "join")
    return Plan(family, "io")


# ComfyUI a75193d. Both the join and CUDA routes replace the selected Wan method.
_WAN_METHODS = {
    ("wan21", "encode"): "597becf54273b5c5fcb17933c01cba0d24e84ff4ee47503dc0767d543d587398",
    ("wan21", "decode"): "2aed8b09741a409f589bb491ef08c901b5b3b025233d7d9d64379a8f8818e987",
    ("wan22", "encode"): "7272b7965ea21a31ab9c5ff3cebb773a3b63c37d873b7ebe3cd55c15850c86ff",
    ("wan22", "decode"): "c3bffc29d98b56fe4607b7d899288cb971991e4b5feafbb36f7a6f96dc7345aa",
}


def select(v, value, task, portable):
    if (
        v.latent_dim != 3
        or v.not_video
        or v.output_channels != 3
        or getattr(v, "conv_out_channels", 3) not in (None, 3)
        or v.output_device.type != "cpu"
        or v.disable_offload
    ):
        return None
    if task == "encode":
        if value.ndim != 4 or value.size(-1) != 3:
            return None
        t, h, w = value.shape[:3]
    else:
        if value.ndim != 5 or value.size(0) != 1:
            return None
        ratio = v.spacial_compression_decode()
        t, h, w = 4 * value.size(2) - 3, value.size(3) * ratio, value.size(4) * ratio
    if t <= 1 or (t - 1) % 4 or min(h, w) <= 0:
        return None
    m = v.first_stage_model
    from comfy.ldm.models.autoencoder import AutoencoderKL
    from comfy.ldm.wan import vae, vae2_2

    if type(m) is vae.WanVAE and v.latent_channels == 16:
        family = "wan21"
        profile = (
            m.dim == 96
            and len(m.decoder.upsamples) == 15
            and len(m.encoder.downsamples) == 11
            and "run_up" not in vars(m.decoder)
        )
    elif type(m) is vae2_2.WanVAE and v.latent_channels == 48 and m.patch_size == 2:
        family = "wan22"
        profile = m.dim == 160 and m.decoder.head[2].weight.shape[:3] == (12, 256, 3)
    elif (
        type(m) is AutoencoderKL
        and v.latent_channels == 16
        and m.encoder.carried
        and m.decoder.carried
    ):
        family = "carried"
        profile = (
            m.decoder.conv_out.conv.out_channels == 3
            and m.encoder.conv_in.conv.in_channels == 3
            and not m.decoder.fused_norm
            and not m.encoder.fused_norm
            and m.encoder.time_compress == 4
            and m.encoder.ch == 128
        )
    else:
        return None
    if family != "carried":
        if not (
            m.num_res_blocks == 2
            and not m.attn_scales
            and m.z_dim == v.latent_channels
            and tuple(m.dim_mult) == (1, 2, 4, 4)
            and tuple(m.temperal_downsample) == (False, True, True)
        ):
            return None
    scale = 16 if family == "wan22" else 8
    if (
        v.spacial_compression_encode() != scale
        or v.spacial_compression_decode() != scale
        or h % scale
        or w % scale
    ):
        return None
    # Keep the cat-only path independent of Triton, allocator and card.
    dims = (t, h, w)
    fast = False
    if (
        not portable
        and profile
        and dims in _MEASURED[family]
        and v.device.type == "cuda"
        and value.is_contiguous()
        and value.device.type == "cpu"
        and value.dtype == torch.float32
        and not torch.is_autocast_enabled("cuda")
        and not torch.is_autocast_enabled("cpu")
        and not torch.cuda.is_current_stream_capturing()
    ):
        try:
            from ..wan.comfy import NativeWan

            fast = NativeWan._supported_host(v.device, v.vae_dtype)
        except (ImportError, OSError, AttributeError, RuntimeError, TypeError):
            pass
    plan = choose(family, task, dims, fast)
    if family != "carried" and plan.mode != "io":
        fn = getattr(type(m), task, None)
        source = vae if family == "wan21" else vae2_2
        if (
            task in vars(m)
            or getattr(fn, "__module__", None) != source.__name__
            or not method_matches(fn, _WAN_METHODS[family, task])
        ):
            return None
    return plan


def _containers(m):
    """Share the actual Comfy ops and parameters. Copy only structural nodes."""
    if not m._modules:
        return m
    node = copy(m)
    node._modules = {
        k: _containers(child) if child is not None else None for k, child in m._modules.items()
    }
    return node


@contextmanager
def private(v, task, plan):
    if plan.mode in ("join", "io"):
        yield v.first_stage_model
        return
    view = copy(v)
    view.first_stage_model = _containers(v.first_stage_model)
    try:
        if plan.family == "wan21":
            from .wan21 import variant

            ctx = variant(view, plan.mode, plan.pixel_width)
        elif plan.family == "wan22":
            from .wan22 import apply

            ctx = apply(view, task, plan.mode)
        else:
            from .carried import apply

            ctx = apply(view, task, plan.mode)
        with ctx:
            yield view.first_stage_model
    except (ContextUnavailable, ImportError, OSError, KeyError, ValueError) as err:
        raise Decline("video kernel unavailable") from err


def join(model, x, task, family):
    """ComfyUI Wan encode/decode, replacing cumulative cat with one final cat.

    Derived from comfy/ldm/wan/{vae,vae2_2}.py (GPL-3.0). Keep causal
    buffers, input strides, first chunk, final flag and chunk lengths.
    """
    if family == "wan22":
        from comfy.ldm.wan import vae2_2 as wan

        if task == "decode":
            x = model.conv2(x)
            cache = [None] * wan.count_conv3d(model.decoder)
            parts = [
                model.decoder(z, feat_cache=cache, feat_idx=[0], first_chunk=i == 0)
                for i, z in enumerate(x.split(1, dim=2))
            ]
            return wan.unpatchify(torch.cat(parts, 2), patch_size=model.patch_size)
        x = wan.patchify(x, patch_size=model.patch_size)
        cache = [None] * wan.count_conv3d(model.encoder)
        parts = [
            model.encoder(part, feat_cache=cache, feat_idx=[0])
            for part in (x[:, :, :1], *x[:, :, 1:].split(4, dim=2))
        ]
    else:
        from comfy.ldm.wan import vae as wan

        cache = [None] * wan.count_cache_layers(model.encoder)
        parts = [model.encoder(x[:, :, :1], feat_cache=cache, feat_idx=[0])]
        for i in range(1, x.size(2), 2):
            part = model.encoder(
                x[:, :, i : i + 2], feat_cache=cache, feat_idx=[0], final=i + 2 == x.size(2)
            )
            if part is not None:
                parts.append(part)
    return model.conv1(torch.cat(parts, 2)).chunk(2, dim=1)[0]
