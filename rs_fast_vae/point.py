"""Optional one-pass point projections. Respect the host convolution's output strides."""

import torch
import triton
import triton.language as tl

from .wan.aot import OnePass, UnsupportedKernel


@triton.jit
def project_channels(
    X,
    W,
    B,
    Y,
    pixels,
    C,
    D,
    pitch,
    offset,
    LAST: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
):
    i = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.program_id(1) * N + tl.arange(0, N)
    k = tl.arange(0, K)
    X = X + offset
    acc = tl.full((M, N), 0.0, tl.float32)
    for t in range(C // K):
        p = t * K + k
        if LAST:
            x = tl.load(X + i[:, None] * C + p[None, :], mask=i[:, None] < pixels, other=0.0)
        else:
            x = tl.load(X + i[:, None] + p[None, :] * pitch, mask=i[:, None] < pixels, other=0.0)
        w = tl.load(W + j[None, :] * C + p[:, None], mask=j[None, :] < D, other=0.0)
        acc = tl.dot(x, w, acc)
    # Preserve the native intermediate rounding before the separate bias addition.
    rounded = acc.to(tl.bfloat16).to(tl.float32)
    z = rounded + tl.load(B + j, mask=j < D, other=0.0).to(tl.float32)[None, :]
    tl.store(Y + i[:, None] + j[None, :] * pixels, z, mask=(i[:, None] < pixels) & (j[None, :] < D))


@triton.jit
def project_store(
    X,
    W,
    B,
    Y,
    pixels,
    C,
    D,
    pitch,
    offset,
    main,
    bias_main,
    out_pitch,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
):
    i = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.program_id(1) * N + tl.arange(0, N)
    k = tl.arange(0, K)
    X = X + offset
    acc = tl.full((M, N), 0.0, tl.float32)
    for t in range(C // K):
        p = t * K + k
        x = tl.load(X + i[:, None] + p[None, :] * pitch, mask=i[:, None] < pixels, other=0.0)
        w = tl.load(W + j[None, :] * C + p[:, None], mask=j[None, :] < D, other=0.0)
        acc = tl.dot(x, w, acc)

    # Keep both independent BF16 roundings on the short path and the
    # BF16 add on the main path. Only interior rows are needed here.
    mask = (i[:, None] < pixels) & (j[None, :] < D)
    left = tl.load(main + i[:, None] * D + j[None, :], mask=mask, other=0.0).to(tl.float32)
    left_b = tl.load(bias_main + j, mask=j < D, other=0.0).to(tl.float32)
    right_b = tl.load(B + j, mask=j < D, other=0.0).to(tl.float32)
    a = (left + left_b[None, :]).to(tl.bfloat16).to(tl.float32)
    b = (acc.to(tl.bfloat16).to(tl.float32) + right_b[None, :]).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + i[:, None] + j[None, :] * out_pitch, a + b, mask=mask)


def dispatch_store(run, x, w, b, y, main, bias_main, start):
    c, d = x.size(1), y.size(1)
    n = main.numel() // d
    delta = (x.data_ptr() % 16) // x.element_size()
    base = x if not delta else x.as_strided((1,), (1,), x.storage_offset() - delta)
    run(
        project_store,
        (triton.cdiv(n, 128), triton.cdiv(d, 64)),
        (
            base,
            w,
            b,
            y,
            n,
            c,
            d,
            x.stride(1),
            delta + start * x.size(-1),
            main,
            bias_main,
            y.stride(1),
            128,
            64,
            32,
        ),
        {"num_warps": 4, "enable_fp_fusion": False},
    )


def shortcut_store(x, w, b, main, bias_main, y, start):
    if (
        not _can_project(x, w, b)
        or x.ndim != 5
        or w.shape[2:] != (1, 1, 1)
        or layout(x, w.size(0), torch.cuda.get_device_properties(x.device).multi_processor_count)
        is not False
        or x.size(1) % 32
        or w.size(0) != y.size(1)
        or main.ndim != 5
        or tuple(main.shape) != (1, w.size(0), 1, y.size(-2), x.size(-1))
        or y.shape != main.shape
        or bias_main.shape != (w.size(0),)
        or start < 0
        or start + y.size(-2) > x.size(-2)
        or not y[:, 0].is_contiguous()
        or not main.is_contiguous(memory_format=torch.channels_last_3d)
        or not bias_main.is_contiguous()
        or main.stride(1) != 1
        or y.stride(1) < main.numel() // main.size(1)
        or y.stride(1) * (y.size(1) + 64) >= 2**31
        or any(
            t.is_neg() or t.dtype != x.dtype or t.device != x.device or t.data_ptr() % 16
            for t in (y, bias_main, main)
        )
    ):
        return False
    try:
        dispatch_store(OnePass(x.device), x, w, b, y, main, bias_main, start)
        return True
    except (UnsupportedKernel, ImportError, OSError, AttributeError):
        return False


def dispatch(run, x, weight, bias, y, last):
    c, d = x.size(1), y.size(1)
    pixels = x.numel() // c
    # AOT pointers are aligned. A cropped row need not start there.
    # Rebase inside the same storage and add the BF16 offset at load time.
    # No pixels outside the requested crop participate in the projection.
    delta = (x.data_ptr() % 16) // x.element_size()
    base = x if not delta else x.as_strided((1,), (1,), x.storage_offset() - delta)
    run(
        project_channels,
        (triton.cdiv(pixels, 128), triton.cdiv(d, 64)),
        (base, weight, bias, y, pixels, c, d, x.stride(1), delta, last, 128, 64, 32),
        {"num_warps": 4, "enable_fp_fusion": False},
    )


def layout(x, d, sms):
    """Return the input layout or None. No image-size or checkpoint lookup."""
    if (
        x.ndim not in (4, 5)
        or x.size(0) != 1
        or x.dtype != torch.bfloat16
        or sms not in (36, 66)
        or (x.ndim == 5 and x.size(2) != 1)
    ):
        return None
    c = x.size(1)
    h, w = x.shape[-2:]
    n = h * w
    if min(h, w) < 24 or max(n * d, c * x.stride(1), c * n) + 128 * max(c, d) >= 2**31:
        return None
    # Underfilled grids may select a different native split-K reduction.
    # For NCDHW row strips the channel pitch can span the entire original plane.
    if x.ndim == 5:
        if x.stride()[-2:] != (w, 1) or x.stride(1) < n:
            return None
        if (
            c == d
            and c in (64, 128)
            and x.is_contiguous()
            and (n % 4 == 0 or (3072 <= n <= 4500 and w >= 33))
        ):
            if sms == 36 and n >= 3072 and w >= 32:
                return False
            if sms == 66 and (
                (c == 128 and (n < 80 * sms or n >= 128 * sms))
                or (c == 64 and (n < 128 * sms or n > 256 * sms))
            ):
                return False
        if (
            c in (96, 192, 384)
            and d == 2 * c
            and n >= sms * 128
            and w % (2 if c >= 192 else 8) == 0
        ):
            return False
        if c in (288, 576, 1152) and c == 2 * d and n >= max(8192, sms * 128) and w % 2 == 0:
            return False
        return None
    if c not in (768, 1152) or d not in (c, 3 * c) or n < 3072:
        return None
    # Only the input-facing projection takes the same reduction across
    # odd layouts on both GPUs. Retain native for risky attention outputs.
    if n % 4 and not (3072 <= n <= 4500 and w >= 33 and (sms == 36 or d == 3 * c)):
        return None
    if x.is_contiguous() and d == 3 * c:
        return False
    if x.stride() == (c, 1, c * w, c) and d == c:
        return True
    return None


def _can_project(x, weight, bias):
    if (
        type(x) is not torch.Tensor
        or not x.is_cuda
        or torch.version.hip
        or x.dtype != torch.bfloat16
        or x.ndim not in (4, 5)
        or triton.__version__ != "3.8.0"
        or torch.__version__ != "2.14.0+cu130"
        or torch.backends.cudnn.version() != 92400
        or not torch.backends.cudnn.enabled
        or torch.backends.cudnn.benchmark
        or torch.backends.cudnn.deterministic
        or torch.are_deterministic_algorithms_enabled()
        or torch.is_autocast_enabled("cuda")
        or torch.is_grad_enabled()
        or torch.cuda.current_device() != x.device.index
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    props = torch.cuda.get_device_properties(x.device)
    if (props.major, props.minor, props.multi_processor_count) not in ((8, 9, 66), (12, 0, 36)):
        return False
    for t in (x, weight, bias):
        if (
            type(t) not in (torch.Tensor, torch.nn.Parameter)
            or t.layout != torch.strided
            or t.dtype != x.dtype
            or t.device != x.device
            or t.is_neg()
            or (
                t.data_ptr() % 16
                and (
                    t is not x
                    or t.ndim != 5
                    or t.is_contiguous()
                    or t.stride(-1) != 1
                    or t.untyped_storage().data_ptr() % 16
                )
            )
        ):
            return False
    return (
        weight.ndim == x.ndim
        and weight.is_contiguous()
        and bias.is_contiguous()
        and bias.shape == (weight.size(0),)
        and weight.size(1) == x.size(1)
    )


def project(x, weight, bias):
    """Work with the actual post-cast tensors, never the model's stored weights."""
    if not _can_project(x, weight, bias):
        return None
    if weight.shape[2:] != (1,) * (x.ndim - 2):
        return None
    d = weight.size(0)
    last = layout(x, d, torch.cuda.get_device_properties(x.device).multi_processor_count)
    if last is None:
        return None
    try:
        y = x.new_empty((1, d, *x.shape[2:]))
        dispatch(OnePass(x.device), x, weight, bias, y, last)
        return y
    except (UnsupportedKernel, ImportError, OSError, AttributeError):
        return None


def narrow_output(x, weight, bias):
    """Fill unused output-filter lanes only. Do not modify the input or its halo."""
    if not _can_project(x, weight, bias) or torch.cuda.get_device_capability(x.device) != (12, 0):
        return None
    if (
        weight.shape != (4, 144, 1, 3, 3)
        or x.shape[:3] != (1, 144, 1)
        or not x.is_contiguous()
        or min(x.shape[-2:]) < 32
        or x.size(-1) % 16
        or x.size(-2) % 16
        or x.numel() >= 2**31
    ):
        return None
    pad = torch.nn.functional.pad
    result = torch.nn.functional.conv3d(
        x, pad(weight, (0, 0, 0, 0, 0, 0, 0, 0, 0, 12)), pad(bias, (0, 12)), padding=(0, 1, 1)
    )
    return result[:, :4].clone(memory_format=torch.contiguous_format)
