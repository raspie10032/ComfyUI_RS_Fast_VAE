"""Call-local VAE workspace requests. Do not alter patcher weights or global reserves."""

import os

import torch

MIB = 1 << 20


def _ceil64(value):
    block = 64 * MIB
    return (value + block - 1) // block * block


def image_budget(encode, height, width):
    # BF16 single-frame terminal band path. Cover the larger observed CUDA
    # peaks, full-size activation fallback and allocator slack. No extrapolation
    # beyond the profiled area or to a different norm reduction tree.
    pixels = height * width
    if not 0 < pixels <= 2048**2 or min(height, width) < 1 or height % 16 or width % 16:
        return 0
    if encode:
        return _ceil64(1024 * pixels + 256 * MIB)
    return _ceil64(max(1536 * MIB, 960 * pixels + 384 * MIB))


def image(v, x, encode):
    from comfy.ldm.wan import vae2_2

    from . import norm, providers

    m = v.first_stage_model
    if (
        type(m) is not vae2_2.WanVAE
        or v.latent_dim != 2
        or v.output_channels != 4
        or v.latent_channels != 64
        or v.spacial_compression_decode() != 16
        or v.spacial_compression_encode() != 16
        or x.size(1) != (4 if encode else 64)
        or m.patch_size != 1
        or m.dim != 96
        or m.num_res_blocks != 2
        or tuple(m.dim_mult) != (1, 2, 4, 8, 8)
        or m.attn_scales
        or m.z_dim != 64
        or m.decoder.head[2].weight.shape != (4, 144, 1, 3, 3)
        or vae2_2.STRIP_ELEMS != 2**24
        or x.dtype != torch.float32
        or not torch.backends.cudnn.enabled
        or torch.backends.cudnn.benchmark
        or torch.backends.cudnn.deterministic
        or torch.are_deterministic_algorithms_enabled()
        or not providers.has_activation(v.device, v.vae_dtype)
        or not norm._supports(v.device, v.vae_dtype)
        or x.ndim != 4
        or not (x.is_contiguous() or x.is_contiguous(memory_format=torch.channels_last))
    ):
        return 0
    scale = 1 if encode else 16
    return image_budget(encode, x.shape[-2] * scale, x.shape[-1] * scale)


def budget(v, x, encode, native, stats, *, video=None, operators=False):
    if not operators and not (video and video.mib):
        return native
    try:
        if (
            os.getenv("RS_FAST_VAE_MEMORY", "auto") != "auto"
            or v.disable_offload
            or v.device.type != "cuda"
            or torch.version.hip
            or v.output_device.type != "cpu"
            or x.size(0) != 1
            or x.device.type != "cpu"
            or v.vae_dtype != torch.bfloat16
            or torch.is_autocast_enabled("cuda")
            or torch.is_autocast_enabled("cpu")
            or torch.cuda.is_current_stream_capturing()
            or not v.patcher.is_dynamic()
            or torch.cuda.get_allocator_backend() != "cudaMallocAsync"
        ):
            return native
        if video:
            # 50% slack for allocation-only Wan21 records. Others already
            # include reserved blocks. Never subtract model or context bytes.
            pad = 150 if video.family == "wan21" else 115
            requested = _ceil64(((video.mib * pad + 99) // 100 + 256) * MIB)
        else:
            requested = image(v, x, encode)
        if 0 < requested < native:
            stats["native_workspace_bytes"] = int(native)
            stats["requested_workspace_bytes"] = requested
            return requested
    except (ImportError, TypeError, ValueError, AttributeError, RuntimeError, IndexError):
        pass
    return native
