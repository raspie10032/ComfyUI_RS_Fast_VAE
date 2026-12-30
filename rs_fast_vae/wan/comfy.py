"""Guarded dispatch for ComfyUI's native one-frame WanVAE implementation."""

import logging
from collections import Counter
from contextlib import contextmanager

import torch
import triton

from .. import mode as get_mode
from ..plan import convolution_scope, order
from ..torch_utils import same_bits
from .aot import OnePass, UnsupportedKernel, use_kernels
from .attention import attention
from .fast_ops import run as norm_act
from .rgb import rgb_projection
from .stencil import pointwise, shortcut_projection, spatial_conv

log = logging.getLogger(__name__)


def _valid_grid(h, w):
    """Native cropped dimensions with three stride-2 stages and int32 offsets."""
    return h >= 8 and w >= 8 and h % 8 == w % 8 == 0 and h * w * 96 < 2**31


class NativeWan:
    """One pass per node. Counters are diagnostics only, never dispatch inputs."""

    def __init__(self):
        self.stats = Counter()

    @staticmethod
    def _supported_host(device, dtype):
        if (
            getattr(device, "type", None) != "cuda"
            or torch.version.hip
            or dtype != torch.bfloat16
            or torch.__version__ != "2.14.0+cu130"
            or triton.__version__ != "3.8.0"
            or not torch.backends.cudnn.enabled
            or torch.backends.cudnn.version() != 92400
            or torch.backends.cudnn.deterministic
            or torch.backends.cudnn.benchmark
            or torch.are_deterministic_algorithms_enabled()
            or not torch.backends.cuda.mem_efficient_sdp_enabled()
        ):
            return False
        import comfyui_version

        return comfyui_version.__version__ == "0.49.3" and torch.cuda.get_device_capability(
            device
        ) in {(8, 9), (12, 0)}

    def prepare_placeholders(self, model, sd, dtype, device):
        """Skip casting only uninitialized placeholders about to be replaced by assign=True."""
        if get_mode() not in ("auto", "single"):
            return
        try:
            if not self._supported_host(device, dtype):
                return
            import comfy.model_patcher as mp
            from comfy.ldm.wan import vae as wan

            if (
                mp.CoreModelPatcher is not mp.ModelPatcherDynamic
                or type(model) is not wan.WanVAE
                or model.dim != 96
                or model.z_dim != 16
                or model.training
                or sd is None
            ):
                return
            pending = []
            for path, layer in model.named_modules():
                if layer._load_state_dict_pre_hooks or layer._load_state_dict_post_hooks:
                    return
                if type(layer) not in (wan.CausalConv3d, wan.ops.Conv2d, wan.ops.Conv3d):
                    continue
                p = layer.weight
                w = sd.get(path + ".weight")
                if (
                    type(p) is not torch.nn.Parameter
                    or p.dtype != torch.float32
                    or p.device.type != "cpu"
                    or type(w) is not torch.Tensor
                    or w.shape != p.shape
                    or not p.is_contiguous()
                ):
                    return
                if p.numel() >= 4096:
                    pending.append(
                        (
                            layer,
                            torch.nn.Parameter(
                                torch.empty_like(p, dtype=dtype), requires_grad=p.requires_grad
                            ),
                        )
                    )
        except (
            AttributeError,
            ImportError,
            TypeError,
            ValueError,
            RuntimeError,
            NotImplementedError,
        ):
            return
        for layer, weight in pending:
            layer.weight = weight

    def stage_pixels(self, vae, pixels):
        # Keep the original FP32 pointwise function and CPU BF16 conversion.
        # Only each strip of intermediates lives until its stream copy is submitted.
        if (
            get_mode() not in ("auto", "single")
            or pixels.device.type != "cpu"
            or pixels.dtype != torch.float32
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled("cpu")
            or torch.compiler.is_compiling()
            or pixels.ndim != 5
            or pixels.shape[:3] != (1, 3, 1)
            or not pixels.is_contiguous(memory_format=torch.channels_last_3d)
            or pixels.numel() < 3 * 1440**2
            or getattr(vae, "_rs_pixel_transform", None) is not vae.process_input
        ):
            return None
        # The caller has checked the host. Leave model and kernel eligibility
        # to run(), once all input rows are present. This is the same CPU
        # transform and BF16 cast for the native fallback as for the fast path.
        probe = torch.empty_like(pixels, device=vae.device, dtype=vae.vae_dtype)
        for first in range(0, pixels.size(-2), 128):
            rows = slice(first, first + 128)
            block = vae.process_input(pixels[..., rows, :]).to(vae.vae_dtype)
            probe[..., rows, :].copy_(block, non_blocking=True)
        return probe

    def _eligible(self, model, x, direction):
        device = x.device
        if (
            not self._supported_host(device, x.dtype)
            or direction not in ("encode", "decode")
            or not (
                x.is_contiguous(memory_format=torch.channels_last_3d)
                if direction == "encode"
                else x.is_contiguous()
            )
            or x.data_ptr() % 16
            or not torch.backends.cudnn.enabled
            or torch.backends.cudnn.deterministic
            or not torch.backends.cuda.mem_efficient_sdp_enabled()
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled("cuda")
            or x.ndim != 5
            or x.shape[:3] != (1, 3 if direction == "encode" else 16, 1)
            or model.dim != 96
            or model.z_dim != 16
            or model.num_res_blocks != 2
            or tuple(model.dim_mult) != (1, 2, 4, 4)
            or model.attn_scales
            or model.encoder.conv1.in_channels != 3
            or model.decoder.head[2].out_channels != 3
            or torch.cuda.current_device() != device.index
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        scale = 1 if direction == "encode" else 8
        h, w = x.size(-2) * scale, x.size(-1) * scale
        # The native crop has already run. The three stride-2 stages must
        # leave an integral, nonempty grid. Larger indices use PyTorch.
        if not _valid_grid(h, w):
            return False
        import comfy.model_patcher as mp
        from comfy.ldm.modules.diffusionmodules.model import pytorch_attention
        from comfy.ldm.wan import vae as wan

        if (
            type(model) is not wan.WanVAE
            or type(model.encoder) is not wan.Encoder3d
            or type(model.decoder) is not wan.Decoder3d
            or len(model.encoder.downsamples) != 11
            or len(model.decoder.upsamples) != 15
            or len(model.encoder.middle) != 3
            or len(model.decoder.middle) != 3
        ):
            return False
        for conv, cin, cout, k in (
            (model.encoder.conv1, 3, 96, 3),
            (model.encoder.head[2], 384, 32, 3),
            (model.conv1, 32, 32, 1),
            (model.conv2, 16, 16, 1),
            (model.decoder.conv1, 16, 384, 3),
            (model.decoder.head[2], 96, 3, 3),
        ):
            if (
                type(conv) is not wan.CausalConv3d
                or (conv.in_channels, conv.out_channels) != (cin, cout)
                or conv.kernel_size != (k, k, k)
                or conv.padding != (0, k // 2, k // 2)
                or conv.stride != (1, 1, 1)
                or conv.dilation != (1, 1, 1)
                or conv.groups != 1
                or conv.weight.shape != (cout, cin, k, k, k)
                or conv.bias is None
                or conv.bias.shape != (cout,)
            ):
                return False
        patcher = getattr(model, "current_patcher", None)
        if (
            type(patcher) is not mp.ModelPatcherDynamic
            or patcher.model is not model
            or patcher.hook_patches
            or patcher.forced_hooks
            or patcher.injections
            or patcher.attachments
            or any(patcher.wrappers.values())
            or any(patcher.callbacks.values())
            or patcher.patches
            or patcher.object_patches
            or patcher.weight_wrapper_patches
        ):
            return False
        hooks = torch.nn.modules.module
        if getattr(hooks, "_global_forward_hooks", None) or getattr(
            hooks, "_global_forward_pre_hooks", None
        ):
            return False
        for layer in model.modules():
            if (
                layer.training
                or layer._forward_hooks
                or layer._forward_pre_hooks
                or "forward" in vars(layer)
                or getattr(layer, "weight_lowvram_function", None)
                or getattr(layer, "bias_lowvram_function", None)
                or getattr(layer, "weight_function", None)
                or getattr(layer, "bias_function", None)
            ):
                return False
            if isinstance(layer, wan.RMS_norm) and (
                layer.gamma.dtype != x.dtype
                or layer.gamma.device != device
                or not layer.gamma.is_contiguous()
                or layer.gamma.data_ptr() % 16
                or layer.bias is not None
                or not layer.channel_first
                or layer.scale != layer.gamma.numel() ** 0.5
            ):
                return False
            if (
                isinstance(layer, wan.AttentionBlock)
                and layer.optimized_attention is not pytorch_attention
            ):
                return False
            if isinstance(layer, wan.ResidualBlock):
                parts = layer.residual
                if tuple(map(type, parts)) != (
                    wan.RMS_norm,
                    torch.nn.SiLU,
                    wan.CausalConv3d,
                    wan.RMS_norm,
                    torch.nn.SiLU,
                    torch.nn.Dropout,
                    wan.CausalConv3d,
                ):
                    return False
        return True

    def run(self, model, x, direction, original, *, outer_check=False):
        mode = get_mode()
        try:
            supported = mode in ("single", "auto", "strict") and self._eligible(model, x, direction)
        except (
            AttributeError,
            ImportError,
            TypeError,
            ValueError,
            RuntimeError,
            NotImplementedError,
        ):
            supported = False
        if not supported:
            self.stats["bypass"] += 1
            return original(x)
        try:
            compute = _encode if direction == "encode" else _decode
            dispatch = OnePass(x.device)
            with use_kernels(dispatch), convolution_scope(dispatch.context):
                out = compute(model, x)
        except torch.cuda.OutOfMemoryError:
            self.stats["oom"] += 1
            raise
        except Exception as exc:
            self.stats["errors"] += 1
            log.warning("RS Fast VAE failed. Retrying native %s: %s", direction, exc)
        else:
            if mode == "strict" and not outer_check:
                ref = original(x)
                self.stats["checks"] += 1
                if not same_bits(out, ref):
                    self.stats["mismatch"] += 1
                    log.error("RS Fast VAE mismatch for %s %s", direction, tuple(x.shape))
                return ref
            if direction == "decode":
                # Per-output success marker. Holds no reference to the VAE or other calls.
                out._rs_fast_vae_single_decode = True
            self.stats["single"] += 1
            return out
        return original(x)


def _norm(x, layer, bias=None, *, fresh=False):
    gamma = layer.gamma
    if (
        gamma.device != x.device
        or gamma.dtype != x.dtype
        or layer.bias is not None
        or not layer.channel_first
    ):
        raise ValueError("unsupported RMS_norm")
    # ATen NCHW changes the channel reduction tree for narrower output vectors.
    # Use ATen when the shape changes the reduction width or index type.
    if (
        (x.size(1) != 384 and (x.size(-2) * x.size(-1)) % 4)
        or x.size(-2) * x.size(-1) < 128
        or x.numel() * x.element_size() >= 2**31
    ):
        if bias is not None:
            x = x + bias.view(1, -1, 1, 1, 1)
        return _last(torch.nn.functional.silu(layer(x.contiguous())))
    return norm_act(x, layer, bias=bias, nchw_reduction=True, fresh=fresh)


def _last(x):
    return x.contiguous(memory_format=torch.channels_last_3d)


@contextmanager
def _weights(conv, x):
    """Load only the live time plane for an unpatched spatial convolution.

    Read the current source on every call. ComfyUI retains control of offload,
    casting and any prefetched or patched weights on the normal path.
    """
    import comfy.model_management as mm
    import comfy.ops

    w, b = conv.weight, conv.bias
    if (
        type(w) is torch.nn.Parameter
        and type(b) is torch.nn.Parameter
        and (conv.in_channels, conv.out_channels)
        in ((96, 96), (96, 192), (192, 192), (192, 384), (384, 384))
        and w.shape == (conv.out_channels, conv.in_channels, 3, 3, 3)
        and conv.kernel_size == (3, 3, 3)
        and conv.padding == (0, 1, 1)
        and conv.stride == conv.dilation == (1, 1, 1)
        and conv.groups == 1
        and w.device.type == b.device.type == "cpu"
        and w.dtype == b.dtype == x.dtype
        and w.is_contiguous()
        and b.is_contiguous()
        and not hasattr(conv, "_prefetch")
        and getattr(conv, "_v_signature", 1) is None
        and getattr(conv, "weight_lowvram_function", None) is None
        and getattr(conv, "bias_lowvram_function", None) is None
        and (getattr(conv, "_pin_state", None) or {}).get("fast_disk")
        and not torch.compiler.is_compiling()
    ):
        mm.mark_mmap_dirty(w.untyped_storage())
        mm.mark_mmap_dirty(b.untyped_storage())
        plane = w[:, :, 2:3].contiguous()
        # Overlap this layer's host copies with the previous layer's computation.
        # Record both destinations on the consumer stream before any read.
        stream = mm.get_data_stream(x.device)
        if stream is None:
            yield plane.to(x.device, non_blocking=True), b.to(x.device, non_blocking=True)
            return
        current = torch.cuda.current_stream(x.device)
        with torch.cuda.stream(stream):
            live = plane.to(x.device, non_blocking=True)
            bias = b.to(x.device, non_blocking=True)
        current.wait_stream(stream)
        live.record_stream(current)
        bias.record_stream(current)
        yield live, bias
        return
    with comfy.ops.CastBiasWeightContext(conv, x, offloadable=True) as wb:
        yield wb


def _project(x, conv, norm=None, skip=None):
    import comfy.ops

    comfy.ops.run_every_op()
    with _weights(conv, x) as (weight, bias):
        c, d = x.size(1), weight.size(0)
        supported = (c, d) in ((96, 96), (192, 192), (384, 384), (96, 192), (192, 384))
        if (
            supported
            and weight.shape in ((d, c, 3, 3, 3), (d, c, 1, 3, 3))
            and conv.stride == (1, 1, 1)
            and conv.padding == (0, 1, 1)
            and conv.groups == 1
            and conv.dilation == (1, 1, 1)
        ):
            choice = order(x, d)
            if choice is not None:
                group, parts = choice
                residual = skip.squeeze(2) if skip is not None else None
                try:
                    if (
                        (
                            d == 96
                            or (d == 192 and torch.cuda.get_device_capability(x.device) == (12, 0))
                        )
                        and norm is not None
                        and norm.channel_first
                        and norm.bias is None
                        and norm.scale == d**0.5
                        and x.size(-2) * x.size(-1) % 4 == 0
                        and x.size(-2) * x.size(-1) >= 128
                        and x.size(-2) * x.size(-1) * d * 2 < 2**31
                    ):
                        y = spatial_conv(
                            x.squeeze(2),
                            weight[:, :, -1],
                            bias,
                            residual,
                            group=group,
                            gamma=norm.gamma,
                        )
                        if residual is not None:
                            return y[0].unsqueeze(2), y[1].unsqueeze(2)
                        return y.unsqueeze(2)
                    z = spatial_conv(
                        x.squeeze(2), weight[:, :, -1], bias, residual, group=group, parts=parts
                    ).unsqueeze(2)
                except UnsupportedKernel:
                    pass
                else:
                    return _post(z, skip, norm)
        # Unknown reduction or missing kernel. Retain the original rank, input
        # layout, BF16 bias boundary and residual, including dual-output blocks.
        y = conv._conv_forward(x.contiguous(), weight, bias, autopad="causal_zero")
        if skip is not None:
            y.add_(skip)
        return _post(_last(y), skip, norm)


def _post(y, skip, norm):
    if norm is None:
        return y
    z = _norm(y, norm, fresh=skip is None)
    return z if skip is None else (y, z)


def _full_wave(x, out_channels, *, projection=False):
    # Native pointwise GEMMs can use split-K when there aren't enough tiles.
    # This is an empirical occupancy guard, not an assertion of equivalence.
    # Use strict mode to compare every result to the original node.
    sm = torch.cuda.get_device_properties(x.device).multi_processor_count
    pixels = x.size(-2) * x.size(-1)
    if projection:
        c = x.size(1)
        if c == 16:
            return True  # one K tile
        if c == 32:
            # Preserve the native reduction on small odd layouts.
            return pixels % 2 == 0 or pixels // 64 >= sm
        if c == 384:
            # The attention output can have a singleton batch stride.
            # Both projections can take a different reduction on partial tiles.
            return (
                pixels % 256 == 0
                # A vector-aligned projection with enough channel tiles
                # avoids a native 1x1 dispatch even at partial occupancy.
                or (pixels % 16 == 0 and pixels >= sm * 48)
                or (pixels % 2 == 0 and pixels <= 512)
                or pixels // 128 >= sm
            )
    # Distinct Conv3d reductions occur even at equal areas. On the
    # probed backends a narrow row may select split-K regardless of
    # total occupancy. This is a local guard, not an image size limit.
    if not projection and (x.size(1), out_channels) == (192, 384):
        h, w = x.shape[-2:]
        return w >= 24 and h % 2 == 0 and w % 2 == 0
    if not projection and (x.size(1), out_channels) == (96, 192):
        # Avoid the partial wave, where native split-K was observed.
        return pixels <= sm * 64 or pixels // 128 >= sm
    return pixels // 128 >= sm


def _shortcut(x, conv):
    if isinstance(conv, torch.nn.Identity):
        return x
    if (
        (x.size(1), conv.out_channels) in ((96, 192), (192, 384))
        and conv.kernel_size == conv.stride == conv.dilation == (1, 1, 1)
        and conv.padding == (0, 0, 0)
        and conv.groups == 1
        and _full_wave(x, conv.out_channels)
    ):
        import comfy.ops

        comfy.ops.run_every_op()
        with comfy.ops.CastBiasWeightContext(conv, x, offloadable=True) as (weight, bias):
            try:
                return shortcut_projection(x, weight, bias)
            except UnsupportedKernel:
                pass
    return _last(conv(x.contiguous()))


def _point(x, conv, *, native_last=False):
    if (
        conv.groups == 1
        and all(a == 1 for a in conv.kernel_size + conv.stride + conv.dilation)
        and not any(conv.padding)
        and _full_wave(x, conv.out_channels, projection=True)
    ):
        import comfy.ops

        comfy.ops.run_every_op()
        with comfy.ops.CastBiasWeightContext(conv, x, offloadable=True) as (weight, bias):
            try:
                if x.ndim == 5:
                    return pointwise(_last(x).squeeze(2), weight, bias).unsqueeze(2)
                return pointwise(x.contiguous(memory_format=torch.channels_last), weight, bias)
            except UnsupportedKernel:
                pass
    return conv(x if native_last else x.contiguous())


def _residual(x, module, activated=None, next_norm=None):
    block = module.residual
    if activated is None:
        activated = _norm(x, block[0])
    y = _project(activated, block[2], norm=block[3])
    del activated
    if next_norm is not None:
        return _project(y, block[6], norm=next_norm, skip=_shortcut(x, module.shortcut))
    return _project(y, block[6], skip=_shortcut(x, module.shortcut))


def _resample(x, layer):
    import comfy.ops
    from comfy.ldm.wan.vae import Resample

    if type(layer) is not Resample:
        raise ValueError("unsupported resampler")
    original = x
    x = _last(x).squeeze(2)
    op, conv = layer.resample
    stride = None
    if (
        conv.groups == 1
        and conv.dilation == (1, 1)
        and conv.kernel_size == (3, 3)
        and (conv.out_channels in (96, 192) or (conv.out_channels == 384 and conv.stride == (2, 2)))
        and conv.padding_mode == "zeros"
    ):
        if (
            isinstance(op, torch.nn.ZeroPad2d)
            and op.padding == (0, 1, 0, 1)
            and conv.stride == (2, 2)
            and conv.padding == (0, 0)
            and x.size(1) == conv.out_channels
        ):
            stride = 2
        elif (
            isinstance(op, torch.nn.Upsample)
            and op.mode == "nearest-exact"
            and op.scale_factor in ((2.0, 2.0), 2.0)
            and conv.stride == (1, 1)
            and conv.padding == (1, 1)
            and x.size(1) == 2 * conv.out_channels
        ):
            stride = -2
    choice = order(x, conv.out_channels, stride) if stride is not None else None
    if choice is not None:
        group, parts = choice
        comfy.ops.run_every_op()
        with comfy.ops.CastBiasWeightContext(conv, x, offloadable=True) as (weight, bias):
            try:
                return spatial_conv(
                    x, weight, bias, stride=stride, group=group, parts=parts
                ).unsqueeze(2)
            except UnsupportedKernel:
                pass
    return layer(original.contiguous())


def _attention(x, layer):
    # Normalize in channel-last
    # storage using the same reduction as the unmodified channel-first layer.
    from comfy.ldm.wan.vae import AttentionBlock

    if (
        type(layer) is not AttentionBlock
        or x.shape[2] != 1
        or x.size(-2) * x.size(-1) < 128
        or x.numel() * x.element_size() >= 2**31
    ):
        return layer(x.contiguous())
    x = _last(x)
    y = norm_act(x, layer.norm, act=False, nchw_reduction=True).squeeze(2)
    q, k, v = _point(y, layer.to_qkv).chunk(3, dim=1)
    y = _point(attention(q, k, v, layer.optimized_attention), layer.proj, native_last=True)
    return y.unsqueeze(2) + x


def _layers(x, layers):
    # Transfer ownership to the next block before it allocates its output.
    pre = []
    if isinstance(x, tuple):
        pre.append(x[1])
        x = x[0]
    for i, layer in enumerate(layers):
        if hasattr(layer, "residual"):
            # Reuse an MMA tile for the residual and the next block's normalized input.
            if (
                i + 1 < len(layers)
                and hasattr(layers[i + 1], "residual")
                and layer.out_dim in (96, 192)
                and x.size(1) in (96, 192)
                and x.size(-2) * x.size(-1) % 4 == 0
                and torch.cuda.get_device_capability(x.device) == (12, 0)
            ):
                x, normalized = _residual(
                    _last(x), layer, pre.pop() if pre else None, layers[i + 1].residual[0]
                )
                pre.append(normalized)
                del normalized
            else:
                x = _residual(_last(x), layer, pre.pop() if pre else None)
        elif hasattr(layer, "resample"):
            x = _resample(x, layer)
        else:
            x = _attention(x, layer)
    return x


def _head(x, head):
    y = _norm(_last(x), head[0])
    import comfy.ops

    d = head[2].out_channels
    choice = order(y, d)
    if d in (3, 32) and choice is not None:
        comfy.ops.run_every_op()
        with comfy.ops.CastBiasWeightContext(head[2], y, offloadable=True) as (w, b):
            try:
                return spatial_conv(
                    y.squeeze(2), w[:, :, -1], b, group=choice[0], parts=choice[1]
                ).unsqueeze(2)
            except UnsupportedKernel:
                pass
    return head[2](y.contiguous())


def _input_projection(conv, pixels, norm):
    import comfy.ops

    # ComfyUI feeds the RGB plane in contiguous channels-first order.
    # A three-channel FMA and a padded tensor-core tap differ after rounding.
    expected = (16, 1) if torch.cuda.get_device_capability(pixels.device) == (8, 9) else (1, 1)
    if (
        pixels.is_contiguous(memory_format=torch.channels_last_3d)
        and order(pixels, 96) == expected
        and pixels.numel() // 3 >= 128
        and pixels.numel() // 3 * 96 * pixels.element_size() < 2**31
    ):
        comfy.ops.run_every_op()
        with comfy.ops.CastBiasWeightContext(conv, pixels, offloadable=True) as (weight, bias):
            packed = weight[:, :, -1].permute(1, 2, 3, 0).contiguous()
            if (
                torch.cuda.get_device_capability(pixels.device) == (12, 0)
                and norm.channel_first
                and norm.bias is None
                and norm.scale == 96**0.5
            ):
                return rgb_projection(pixels, packed, bias, norm.gamma)
            return rgb_projection(pixels, packed, bias)
    return _last(conv(pixels.contiguous()))


def _encode(model, pixels):
    enc = model.encoder
    x = _layers(
        _input_projection(enc.conv1, pixels, enc.downsamples[0].residual[0]), enc.downsamples
    )
    x = _layers(x, enc.middle)
    return _point(_head(x, enc.head), model.conv1).chunk(2, dim=1)[0].contiguous()


def _decode(model, z):
    dec = model.decoder
    import comfy.ops

    x = _point(z, model.conv2)
    if order(x, 384) == (16, 1):
        comfy.ops.run_every_op()
        with comfy.ops.CastBiasWeightContext(dec.conv1, x, offloadable=True) as (w, b):
            x = spatial_conv(_last(x).squeeze(2), w[:, :, -1], b, group=16).unsqueeze(2)
    else:
        x = dec.conv1(x.contiguous())
    x = _layers(x, dec.middle)
    return _head(_layers(x, dec.upsamples), dec.head)
