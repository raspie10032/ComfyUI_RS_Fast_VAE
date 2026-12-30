"""Single-frame Wan SDPA. The CUDA kernel is optional and bound to a CUDA context."""

import ctypes
import logging
from functools import lru_cache
from pathlib import Path

import torch

from .. import compat

log = logging.getLogger(__name__)


def _check(status):
    if status[0]:
        raise RuntimeError(str(status[0]))
    return status[1] if len(status) > 1 else None


def compile_attention(sm, full_tiles=False, long_tail=False):
    from cuda.bindings import nvrtc

    source = Path(__file__).with_name("attention.cu").read_bytes()
    prog = _check(nvrtc.nvrtcCreateProgram(source, b"attention.cu", 0, [], []))
    try:
        opts = [
            f"--gpu-architecture=sm_{sm}".encode(),
            b"--fmad=false",
            b"--std=c++17",
            b"-DUN=48" if sm == 89 or full_tiles or long_tail else b"-DUN=8",
            b"-DLONG_TAIL=1" if long_tail else b"-DLONG_TAIL=0",
            b"-DFULL_TILES=1" if full_tiles else b"-DFULL_TILES=0",
        ]
        _check(nvrtc.nvrtcCompileProgram(prog, len(opts), opts))
        code = bytearray(_check(nvrtc.nvrtcGetCUBINSize(prog)))
        _check(nvrtc.nvrtcGetCUBIN(prog, code))
    finally:
        nvrtc.nvrtcDestroyProgram(prog)
    return code


def file_name(sm, full_tiles, long_tail):
    return f"sm{sm}-attention-{int(full_tiles)}{int(long_tail)}.cubin"


@lru_cache(maxsize=8)
def _build(context_id, sm, full_tiles=False, long_tail=False):
    from cuda.bindings import driver

    code = Path(__file__).with_name(file_name(sm, full_tiles, long_tail)).read_bytes()
    module = _check(driver.cuModuleLoadData(code))
    try:
        return module, _check(driver.cuModuleGetFunction(module, b"run"))
    except Exception:
        driver.cuModuleUnload(module)
        raise


def _pack(k, v):
    # Row groups of 128. Pad only the last tile. Its score mask excludes every
    # padded key before exponentiation. Each lane reads four pairs as uint4.
    n = k.size(0)
    if n % 128:
        k, v = [torch.nn.functional.pad(t, (0, 0, 0, -n % 128)) for t in (k, v)]
    a = k.view(-1, 4, 4, 8, 48, 4, 2).permute(0, 1, 4, 3, 5, 2, 6).contiguous()
    b = v.view(-1, 16, 4, 2, 4, 3, 4, 8).permute(0, 4, 5, 1, 7, 2, 6, 3).contiguous()
    return a, b


def _launch(q, k, v, fn, *, direct=False):
    from cuda.bindings import driver

    n = q.size(0)
    if direct:
        from .packing import direct_pack

        sk, sv = direct_pack(k, v)
    else:
        sk, sv = _pack(k.contiguous(), v.contiguous())
    y = torch.empty_like(q)
    params = [ctypes.c_void_p(i.data_ptr()) for i in (q, sk, sv, y)]
    params += [ctypes.c_int(n), ctypes.c_float(384**-0.5)]
    buf = (ctypes.c_void_p * len(params))(*[ctypes.addressof(i) for i in params])
    stream = torch.cuda.current_stream(q.device).cuda_stream
    _check(
        driver.cuLaunchKernel(
            fn, (n + 15) // 16, 1, 1, 128, 1, 1, 0, stream, ctypes.addressof(buf), 0
        )
    )
    return y


def _efficient_selected(q, k, v):
    """Use the native SDPA dispatcher's decision, without executing attention."""
    try:
        import comfy.ops as ops
        from torch.nn.attention import SDPBackend, sdpa_kernel

        # ComfyUI's pytorch_attention creates contiguous [1, 1, HW, C].
        # _fused_sdp_choice reads only shape/stride/device/dtype. Describe those
        # layouts over the actual storage without copying three projection planes.
        n = q.shape[-2] * q.shape[-1]
        args = [a.as_strided((1, 1, n, 384), (n * 384, n * 384, 384, 1)) for a in (q, k, v)]
        with sdpa_kernel(ops.SDPA_BACKEND_PRIORITY, set_priority=True):
            return torch._fused_sdp_choice(*args) == int(SDPBackend.EFFICIENT_ATTENTION)
    except (ImportError, AttributeError, TypeError, ValueError, RuntimeError):
        return False


def attention(q, k, v, original):
    from comfy.ldm.modules.diffusionmodules.model import pytorch_attention

    if (
        original is not pytorch_attention
        or q.ndim != 4
        or q.shape[:2] != (1, 384)
        or not q.is_cuda
        or not compat.current_stream_supported(q.device)
        or q.dtype != torch.bfloat16
        or any(t.shape != q.shape or t.device != q.device or t.dtype != q.dtype for t in (k, v))
        or not torch.backends.cuda.mem_efficient_sdp_enabled()
        # Native SDPA is cheaper on short sequences. All kernel addressing
        # uses signed 32-bit offsets, including the rounded-up packing tile.
        or q.size(2) * q.size(3) < 8192
        or (q.size(2) * q.size(3) + 127) // 128 * 128 * 1152 >= 2**31
        or not _efficient_selected(q, k, v)
    ):
        return original(q, k, v)
    major, minor = torch.cuda.get_device_capability(q.device)
    sm = major * 10 + minor
    if sm not in (89, 120):
        return original(q, k, v)
    try:
        context_id = compat.current_context()[1]
        length = q.size(2) * q.size(3)
        full_tiles = sm == 120 and length >= 255**2 and length % 128 == 0
        long_tail = sm == 120 and length >= 255**2 and not full_tiles
        _, fn = _build(context_id, sm, full_tiles, long_tail)
    except (ImportError, AttributeError, OSError, ValueError, TypeError, RuntimeError) as exc:
        log.warning("Using ComfyUI SDPA. CUDA attention setup failed: %s", exc)
        return original(q, k, v)
    a, b, c = [t.movedim(1, -1).reshape(-1, 384) for t in (q, k, v)]
    direct = (
        sm == 120
        and (a.size(0) >= 255**2 or a.size(0) % 128 != 0)
        and all(t.stride(1) == 1 and t.stride(0) in (384, 1152) for t in (b, c))
    )
    z = _launch(a.contiguous(), b, c, fn, direct=direct)
    return z.view(1, q.size(2), q.size(3), 384).movedim(-1, 1)
