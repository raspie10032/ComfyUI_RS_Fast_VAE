"""Ahead-of-time kernel dispatch. No checkpoint, input or verification history."""

import ctypes
import json
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

import torch

from .. import compat
from .attention import _check

_dispatch = ContextVar("rs_native_dispatch", default=None)


@contextmanager
def use_kernels(execute):
    token = _dispatch.set(execute)
    try:
        yield
    finally:
        _dispatch.reset(token)


def layout(fn, args, options):
    # Specialize only on program constants. Runtime integers never carry
    # divisibility assumptions. All pointers have the same checked alignment.
    description = []
    for i, arg in enumerate(args):
        if i in fn.constexprs or arg is None:
            description.append(["constexpr", arg])
        elif isinstance(arg, torch.Tensor):
            if not arg.is_cuda or arg.dtype != torch.bfloat16 or arg.data_ptr() % 16:
                raise ValueError("Unsupported pointer")
            description.append("*bf16")
        elif isinstance(arg, float):
            description.append("fp32")
        elif type(arg) is int and 0 <= arg < 2**31:
            description.append("i32")
        else:
            raise TypeError("Unsupported kernel argument")
    key = json.dumps([fn.__name__, description, options], sort_keys=True, separators=(",", ":"))
    return key, description


@lru_cache(maxsize=2)
def _manifest(sm):
    return json.loads(Path(__file__).with_name(f"sm{sm}.json").read_text())


@lru_cache(maxsize=None)
def _module(context_id, sm, key):
    """Keep only CUDA program handles, just as for the compiled attention kernel."""
    from cuda.bindings import driver as d

    info = _manifest(sm)[key]
    code = Path(__file__).with_name(info["file"]).read_bytes()
    mod = _check(d.cuModuleLoadData(code))
    try:
        fn = _check(d.cuModuleGetFunction(mod, info["name"].encode()))
        shared = info["shared"]
        if shared >= 48 * 1024:
            attr = d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            _check(d.cuFuncSetAttribute(fn, attr, shared))
        return mod, fn, shared, info["threads"]
    except Exception:
        d.cuModuleUnload(mod)
        raise


class UnsupportedKernel(KeyError):
    """A legal operation that was not built for this instruction set."""


class OnePass:
    def __init__(self, device):
        from cuda.bindings import driver as d

        self.cuda = d
        self.device = device
        if device.type != "cuda" or device.index != torch.cuda.current_device():
            raise compat.ContextUnavailable("CUDA device is not current")
        self.context_id = compat.current_context()[1]
        major, minor = torch.cuda.get_device_capability(device)
        self.sm = major * 10 + minor

    def __call__(self, fn, grid, args, options):
        key, desc = layout(fn, args, options)
        if key not in _manifest(self.sm):
            raise UnsupportedKernel(key)
        if (
            self.device.index != torch.cuda.current_device()
            or compat.current_context()[1] != self.context_id
        ):
            raise compat.ContextUnavailable("CUDA context changed during the kernel pass")
        _, function, shared, threads = _module(self.context_id, self.sm, key)
        params = []
        for arg, kind in zip(args, desc, strict=True):
            if kind == "*bf16":
                if arg.device != self.device:
                    raise ValueError("mixed devices")
                params.append(ctypes.c_void_p(arg.data_ptr()))
            elif kind == "fp32":
                params.append(ctypes.c_float(arg))
            elif kind == "i32":
                params.append(ctypes.c_int(arg))
        # Triton 3.8 emits two additional global/profile scratch pointers.
        # The builder rejects programs with a nonzero scratch requirement.
        params.extend([ctypes.c_void_p(), ctypes.c_void_p()])
        ptrs = (ctypes.c_void_p * len(params))(*(ctypes.addressof(x) for x in params))
        stream = torch.cuda.current_stream(self.device).cuda_stream
        gx, gy, gz = (*grid, *([1] * (3 - len(grid))))
        _check(
            self.cuda.cuLaunchKernel(
                function, gx, gy, gz, threads, 1, 1, shared, stream, ctypes.addressof(ptrs), 0
            )
        )


def launch(fn, grid):
    execute = _dispatch.get()
    if execute is None:
        # Development calls outside the ComfyUI adapter can use Triton directly.
        return fn[grid]
    return lambda *args, **options: execute(fn, grid, args, options)
