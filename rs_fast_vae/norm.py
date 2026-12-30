"""Optional elementwise normalization backend, independent of VAE layout or name."""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch


def _checked(result):
    if result[0]:
        raise RuntimeError(str(result[0]))
    return result[1] if len(result) > 1 else None


@lru_cache(maxsize=16)
def _load(context, sm):
    from cuda.bindings import driver

    path = Path(__file__).with_name(f"norm-sm{sm}.cubin")
    if not path.is_file():
        return None
    module = _checked(driver.cuModuleLoadData(path.read_bytes()))
    try:
        return module, _checked(driver.cuModuleGetFunction(module, b"norm_tail"))
    except Exception:
        driver.cuModuleUnload(module)
        raise


def try_norm(x, gain, scale):
    if (
        not x.is_cuda
        or torch.version.hip
        or x.dtype != torch.bfloat16
        or x.ndim not in (4, 5)
        or x.shape[0] != 1
        or x.is_neg()
        or gain.is_neg()
        or not 0 < x.numel() < 2**31
        or gain.device != x.device
        or gain.dtype != x.dtype
        or not gain.is_contiguous()
        or gain.numel() != x.size(1)
        or torch.is_autocast_enabled()
    ):
        return None
    last = not x.is_contiguous()
    fmt = torch.channels_last if x.ndim == 4 else torch.channels_last_3d
    if last and not x.is_contiguous(memory_format=fmt):
        return None
    try:
        from cuda.bindings import driver

        if (
            torch.cuda.current_device() != x.device.index
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        major, minor = torch.cuda.get_device_capability(x.device)
        handle = _load(int(_checked(driver.cuCtxGetCurrent())), major * 10 + minor)
        if not handle:
            return None
    except (ImportError, AttributeError, OSError, TypeError, RuntimeError):
        return None
    n = x.numel() // x.size(1)
    if not last and _plane_tree(x, x.size(1), n):
        try:
            out = torch.empty_like(x)
            if _launch(
                x,
                "wide_norm",
                ((n + 31) // 32, 1),
                (32, 16),
                x,
                gain,
                out,
                n,
                x.stride(1),
                x.size(1),
                scale,
                0,
            ):
                return out
        except (AttributeError, TypeError, RuntimeError, OSError):
            return None
    # Keep ATen's reduction for other layouts and spatial alignments.
    norm = x.norm(2.0, 1, keepdim=True).clamp_min_(1e-12)
    if not norm.is_contiguous():
        return None
    out = torch.empty_like(x)
    width = x.size(1) if last else x.numel() // x.size(1)
    params = [ctypes.c_void_p(v.data_ptr()) for v in (x, norm, gain, out)]
    params.extend(
        [ctypes.c_uint(x.numel()), ctypes.c_uint(width), ctypes.c_uint(last), ctypes.c_float(scale)]
    )
    ptrs = (ctypes.c_void_p * len(params))(*(ctypes.addressof(p) for p in params))
    stream = torch.cuda.current_stream(x.device).cuda_stream
    try:
        _checked(
            driver.cuLaunchKernel(
                handle[1],
                (x.numel() + 255) // 256,
                1,
                1,
                256,
                1,
                1,
                0,
                stream,
                ctypes.addressof(ptrs),
                0,
            )
        )
    except (AttributeError, TypeError, RuntimeError, OSError):
        return None
    return out


@lru_cache(maxsize=48)
def _pointwise(context, sm, name):
    from cuda.bindings import driver

    handles = _load(context, sm)
    if handles is None:
        return None
    return _checked(driver.cuModuleGetFunction(handles[0], name.encode()))


def _launch(x, name, grid, block, *values):
    from cuda.bindings import driver

    major, minor = torch.cuda.get_device_capability(x.device)
    handle = _pointwise(int(_checked(driver.cuCtxGetCurrent())), major * 10 + minor, name)
    if handle is None:
        return False
    args = [
        ctypes.c_void_p(v.data_ptr())
        if isinstance(v, torch.Tensor)
        else ctypes.c_float(v)
        if isinstance(v, float)
        else ctypes.c_uint(v)
        for v in values
    ]
    ptrs = (ctypes.c_void_p * len(args))(*(ctypes.addressof(p) for p in args))
    _checked(
        driver.cuLaunchKernel(
            handle,
            *grid,
            1,
            *block,
            1,
            0,
            torch.cuda.current_stream(x.device).cuda_stream,
            ctypes.addressof(ptrs),
            0,
        )
    )
    return True


def _plane_tree(x, c, n):
    # ATen CUDA Reduce.cuh uses four independent output lanes for
    # aligned contiguous spatial dimensions, with a four-warp split
    # for these channel counts. Smaller grids or a different pitch
    # can change the summation tree. Leave those reductions in ATen.
    return (
        64 <= c < 1024
        and c % 16 == 0
        and n >= 128
        and n % 4 == 0
        and x.stride(1) % 4 == 0
        and x.data_ptr() % 8 == 0
        and c * x.stride(1) * x.element_size() < 2**31
        and torch.__version__ == "2.14.0+cu130"
    )


def norm_silu(x, gain, scale, logical_first=False):
    """Exact channel L2 -> gain -> positive zero -> SiLU in consumer layout."""
    if (
        not x.is_cuda
        or torch.version.hip
        or x.dtype != torch.bfloat16
        or x.ndim not in (4, 5)
        or x.size(0) != 1
        or not 0 < x.numel() < 2**31
        or x.dtype != gain.dtype
        or gain.device != x.device
        or gain.numel() != x.size(1)
        or not gain.is_contiguous()
        or x.is_neg()
        or gain.is_neg()
        or torch.cuda.current_device() != x.device.index
        or torch.cuda.is_current_stream_capturing()
        or torch.is_autocast_enabled()
        or type(scale) is not float
    ):
        return None
    c = x.size(1)
    n = x.numel() // c
    fmt = torch.channels_last if x.ndim == 4 else torch.channels_last_3d
    last = x.is_contiguous(memory_format=fmt) and x.stride(1) == 1
    if not last and (
        logical_first or not x[:, 0].is_contiguous() or x.stride(1) < n or c * x.stride(1) >= 2**32
    ):
        return None
    if not last and c > 32 * 65535:
        return None
    if logical_first and (
        torch.__version__ != "2.14.0+cu130"
        or n % 4
        or n < 128
        or c % 16
        or not 64 <= c < 1024
        or x.data_ptr() % 8
        or x.numel() * x.element_size() >= 2**31
    ):
        return None
    out = torch.empty_like(x, memory_format=fmt)
    try:
        if logical_first:
            # For this route the producer's native convolution emitted contiguous
            # NCHW. Preserve its four-vector reduction on the changed layout.
            ok = _launch(
                x, "norm_act_planes", ((n + 15) // 16, 1), (256, 1), x, gain, out, n, c, scale
            )
        elif (
            last
            and n >= 32
            and x.numel() * 2 < 2**31
            and c % 16 == 0
            and 64 <= c <= 1152
            and x.data_ptr() % 16 == 0
            and torch.__version__ == "2.14.0+cu130"
        ):
            ok = _launch(
                x, "fused_last_act", ((n + 7) // 8, 1), (256, 1), x, gain, out, n, c, scale
            )
        elif not last and _plane_tree(x, c, n) and c not in (64, 96, 128, 144, 192, 256, 288, 320):
            ok = _launch(
                x,
                "wide_norm",
                ((n + 31) // 32, 1),
                (32, 16),
                x,
                gain,
                out,
                n,
                x.stride(1),
                c,
                scale,
                1,
            )
        elif not last and _plane_tree(x, c, n):
            ok = _launch(
                x,
                f"fused_planes_{c}",
                ((n + 31) // 32, 1),
                (32, 16),
                x,
                gain,
                out,
                n,
                x.stride(1),
                scale,
            )
        else:
            rms = x.norm(2.0, 1, keepdim=True).clamp_min_(1e-12)
            if not rms.is_contiguous():
                return None
            if last:
                ok = _launch(
                    x,
                    "norm_act_last",
                    ((x.numel() + 255) // 256, 1),
                    (256, 1),
                    x,
                    rms,
                    gain,
                    out,
                    n,
                    c,
                    scale,
                )
            else:
                ok = _launch(
                    x,
                    "norm_act_layout",
                    ((n + 31) // 32, (c + 31) // 32),
                    (32, 8),
                    x,
                    rms,
                    gain,
                    out,
                    n,
                    c,
                    x.stride(1),
                    scale,
                )
    except (ImportError, RuntimeError, TypeError, OSError, AttributeError):
        return None
    return out if ok else None


def mean2x2(x):
    if (
        not x.is_cuda
        or torch.version.hip
        or x.ndim != 5
        or x.shape[0] != 1
        or x.shape[2] != 1
        or x.dtype != torch.bfloat16
        or x.shape[3] % 2
        or x.shape[4] % 2
        or not x.is_contiguous(memory_format=torch.channels_last_3d)
        or x.is_neg()
        or not 0 < x.numel() < 2**31
        or x.size(1) > 32 * 65535
        or torch.is_autocast_enabled()
        or torch.cuda.current_device() != x.device.index
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    h, w, c = x.size(3) // 2, x.size(4) // 2, x.size(1)
    if h * w < 128:
        return None
    out = x.new_empty((1, c, 1, h, w))
    try:
        ok = _launch(
            x, "plane_mean", ((h * w + 31) // 32, (c + 31) // 32), (32, 8), x, out, h, w, c
        )
    except (ImportError, RuntimeError, TypeError, OSError, AttributeError):
        return None
    return out if ok else None


def move_planes(x, skip, out, bias=None):
    if (
        not x.is_cuda
        or torch.version.hip
        or x.ndim not in (4, 5)
        or x.shape[0] != 1
        or x.dtype != torch.bfloat16
        or x.is_neg()
        or x.stride(1) != 1
        or not x.is_contiguous(
            memory_format=torch.channels_last if x.ndim == 4 else torch.channels_last_3d
        )
        or not 0 < x.numel() < 2**31
        or x.size(1) > 32 * 65535
        or torch.is_autocast_enabled()
        or torch.cuda.current_device() != x.device.index
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    c = x.size(1)
    n = x.numel() // c
    for t in (out, skip):
        if t is not None and (
            t.device != x.device
            or t.dtype != x.dtype
            or t.shape != x.shape
            or t.is_neg()
            or not t[:, 0].is_contiguous()
            or t.stride(1) < n
            or t.stride(1) * c >= 2**32
            or t.untyped_storage() is x.untyped_storage()
        ):
            return False
    if skip is not None and skip.untyped_storage() is out.untyped_storage():
        return False
    try:
        return _launch(
            x,
            "move_planes",
            ((n + 31) // 32, (c + 31) // 32),
            (32, 8),
            x,
            skip if skip is not None else x,
            out,
            n,
            c,
            skip.stride(1) if skip is not None else 0,
            out.stride(1),
            bias if bias is not None else x,
            int(bias is not None),
        )
    except (ImportError, RuntimeError, TypeError, OSError, AttributeError):
        return False


def _supports(device, dtype):
    if device.type != "cuda" or torch.version.hip or dtype != torch.bfloat16:
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return Path(__file__).with_name(f"norm-sm{major * 10 + minor}.cubin").is_file()


norm_silu.supports = _supports


def can_expand(source, skip, sc):
    return (
        source.is_cuda
        and source.dtype == torch.bfloat16
        and not torch.version.hip
        and source.numel() * 4 < 2**31
        and skip.numel() < 2**31
        and 0 < sc.out_channels <= 32 * 65535
        and sc.out_channels * sc.factor_t * 4 < 2**31
        and sc.out_channels % 16 == 0
        and min(source.shape[-2:]) >= 2
        and torch.cuda.current_device() == source.device.index
        and not torch.cuda.is_current_stream_capturing()
        and torch.backends.cudnn.enabled
        and not torch.backends.cudnn.benchmark
        and not torch.backends.cudnn.deterministic
        and not torch.are_deterministic_algorithms_enabled()
        and torch.backends.cudnn.version() == 92400
        and torch.__version__ == "2.14.0+cu130"
        and _supports(source.device, source.dtype)
    )


def expand2(x):
    c, h, w = x.shape[1:]
    out = torch.empty(
        (1, c, h * 2, w * 2), device=x.device, dtype=x.dtype, memory_format=torch.channels_last
    )
    try:
        if _launch(
            x,
            "expand_layout2",
            ((h * w + 31) // 32, (c + 31) // 32),
            (32, 8),
            x,
            out,
            h * w,
            c,
            x.stride(1),
            w,
        ):
            return out
    except (ImportError, RuntimeError, TypeError, OSError, AttributeError):
        pass
    return None


def store2(y, skip, out, sc, bias=None):
    if (
        not y.is_contiguous(memory_format=torch.channels_last)
        or y.dtype != out.dtype
        or y.device != out.device
        or y.shape != out.shape
        or y.is_neg()
    ):
        return False
    c, h, w = y.shape[1:]
    try:
        return _launch(
            y,
            "skip_store2",
            ((h * w + 31) // 32, (c + 31) // 32),
            (32, 8),
            y,
            skip,
            bias if bias is not None else y,
            out,
            h * w,
            c,
            w,
            skip.stride(1),
            out.stride(1),
            sc.repeats,
            sc.factor_t,
            int(bias is not None),
        )
    except (ImportError, RuntimeError, TypeError, OSError, AttributeError):
        return False


def biased_act(x, bias, gain, scale):
    c = x.size(1)
    n = x.numel() // c
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or torch.version.hip
        or x.ndim != 5
        or x.shape[0] != 1
        or x.shape[2] != 1
        or x.is_neg()
        or bias.device != x.device
        or bias.dtype != x.dtype
        or not bias.is_contiguous()
        or bias.is_neg()
        or gain.device != x.device
        or gain.dtype != x.dtype
        or not gain.is_contiguous()
        or gain.is_neg()
        or gain.numel() != c
        or bias.numel() != c
        or not x.is_contiguous(memory_format=torch.channels_last_3d)
        or x.stride(1) != 1
        or not 64 <= c <= 576
        or c % 16
        or n < 128
        or n % 4
        or x.data_ptr() % 8
        or x.numel() >= 2**30
        or torch.is_autocast_enabled()
        or type(scale) is not float
        or torch.__version__ != "2.14.0+cu130"
        or torch.cuda.current_device() != x.device.index
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    steps = next(s for s in (6, 9, 12, 18, 24, 36) if s * 16 >= c)
    y = torch.empty_like(x)
    try:
        if _launch(
            x, f"bias_act_{steps}", ((n + 15) // 16, 1), (256, 1), x, bias, gain, y, n, c, scale
        ):
            return y
    except (ImportError, RuntimeError, TypeError, OSError, AttributeError):
        pass
    return None


class SplitUnavailable(Exception):
    """A compact pitch cannot silently use the normal unsplit reduction."""


def split_activation(x, gain, scale):
    c = x.size(1)
    n = x.numel() // c
    if not (
        x.is_cuda
        and not torch.version.hip
        and 128 <= c <= 320
        and c % 32 == 0
        and x.dtype == torch.bfloat16
        and x.ndim == 5
        and x.size(0) == x.size(2) == 1
        and gain.dtype == x.dtype
        and gain.device == x.device
        and gain.is_contiguous()
        and gain.numel() == c
        and not gain.is_neg()
        and not x.is_neg()
        and x[:, 0].is_contiguous()
        and x.stride(1) >= n
        and _plane_tree(x, c, n)
        and torch.cuda.current_device() == x.device.index
        and not torch.cuda.is_current_stream_capturing()
    ):
        raise SplitUnavailable
    out = torch.empty_like(x, memory_format=torch.channels_last_3d)
    try:
        if _launch(
            x,
            "split_plane_act",
            ((n + 15) // 16, 1),
            (16, 32),
            x,
            gain,
            out,
            n,
            x.stride(1),
            c,
            scale,
        ):
            return out
    except (ImportError, RuntimeError, OSError, TypeError, AttributeError) as exc:
        raise SplitUnavailable from exc
    raise SplitUnavailable


def residual_head(x, b, skip, gain, out, scale):
    """Consume the biased convolution, shortcut and spatially local head."""
    c = x.size(1)
    n = x.numel() // c
    if (
        not x.is_cuda
        or torch.version.hip
        or x.dtype != torch.bfloat16
        or x.ndim != 5
        or x.size(0) != 1
        or x.size(2) != 1
        or b is None
        or not 64 <= c <= 320
        or not x.is_contiguous(memory_format=torch.channels_last_3d)
        or x.stride(1) != 1
        or not _plane_tree(out, c, out.stride(1))
        or c % 16
        or x.is_neg()
        or not all(
            t.device == x.device and t.dtype == x.dtype and not t.is_neg()
            for t in (skip, gain, b, out)
        )
        or not all(t.is_contiguous() and t.numel() == c for t in (b, gain))
        or not all(
            t.shape == x.shape and t[:, 0].is_contiguous() and n <= t.stride(1) < 2**31 // c
            for t in (skip, out)
        )
        or type(scale) is not float
        or torch.cuda.current_device() != x.device.index
        or torch.cuda.is_current_stream_capturing()
        or torch.is_autocast_enabled()
    ):
        return False
    try:
        return _launch(
            x,
            "residual_head",
            ((n + 31) // 32, 1),
            (32, 16),
            x,
            b,
            skip,
            gain,
            out,
            n,
            c,
            skip.stride(1),
            out.stride(1),
            scale,
        )
    except (RuntimeError, TypeError, OSError, ImportError, AttributeError):
        return False


def _parts(c, n, sms, threads):
    """Aligned NCHW, four adjacent outputs per thread, 32 x 4 threads/CTA."""
    blocks = (n + 127) // 128
    target = (threads // 128) * sms
    work = (c + 3) // 4
    if work < 256 or blocks > target:
        return 1
    return min(max((target + blocks - 1) // blocks, (work + 255) // 256), (work + 15) // 16)


def bridge(x, gain, scale, logical_first, bias=None):
    """Match a wide NCHW reduction, including cuBLAS-independent CTA splitting."""
    if (
        type(x) is not torch.Tensor
        or not x.is_cuda
        or torch.version.hip
        or x.dtype != torch.bfloat16
        or x.ndim not in (4, 5)
        or x.shape[0] != 1
        or (x.ndim == 5 and x.shape[2] != 1)
        or x.is_neg()
        or x.layout != torch.strided
        or not 0 < x.numel() < 2**30
        or x.data_ptr() % 8
        or type(scale) is not float
        or torch.__version__ != "2.14.0+cu130"
        or torch.is_autocast_enabled()
        or torch.cuda.current_device() != x.device.index
        or torch.cuda.is_current_stream_capturing()
        or torch.is_grad_enabled()
    ):
        return None
    c = x.size(1)
    n = x.numel() // c
    if not 1024 <= c <= 2048 or c % 16 or n < 128 or n % 4:
        return None
    for v in (gain, bias):
        if v is not None and (
            v.dtype != x.dtype
            or v.device != x.device
            or v.numel() != c
            or not v.is_contiguous()
            or v.is_neg()
        ):
            return None
    fmt = torch.channels_last if x.ndim == 4 else torch.channels_last_3d
    if logical_first:
        if x.stride(1) != 1 or not x.is_contiguous(memory_format=fmt):
            return None
    elif (
        not x[:, 0].is_contiguous()
        or x.stride(1) < n
        or x.stride(1) % 4
        or c * x.stride(1) >= 2**30
    ):
        return None
    props = torch.cuda.get_device_properties(x.device)
    parts = _parts(c, n, props.multi_processor_count, props.max_threads_per_multi_processor)
    out = torch.empty_like(x, memory_format=fmt)
    try:
        if _launch(
            x,
            "bridge_from_last" if logical_first else "bridge_to_last",
            ((n + 31) // 32, 1),
            (32, 16),
            x,
            bias if bias is not None else x,
            gain,
            out,
            n,
            c,
            x.stride(1),
            parts,
            int(bias is not None),
            scale,
        ):
            return out
    except (ImportError, AttributeError, TypeError, RuntimeError, OSError):
        pass
    return None
